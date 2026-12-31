"""V7 offline, privacy-conscious batch drift and outcome monitoring.

The reference is derived from already inspected development data. The demo
uses controlled synthetic perturbations, not fresh student observations.
"""
import argparse
import bisect
import csv
import json
import math
import statistics as st
from pathlib import Path

from .audit import clip, interval, validate_profile
from .data import CATEGORICAL, FEATURES, load_dataset
from .experiments import metrics, predict
from .release import canonical, load_release, sha256

MIN_BATCH=100
PSI_WARNING=.10
PSI_CRITICAL=.25
INVALID_CRITICAL=.05
MAE_WARNING_INCREASE=.05
MAE_CRITICAL_INCREASE=.10
COVERAGE_WARNING=.85
COVERAGE_CRITICAL=.80

# Fixed, schema-defined bins avoid selecting boundaries from the incoming batch.
CUTS={"Absences":[5,10,15,20,25],"StudyTimeWeekly":[5,10,15],
      "predicted_gpa":[.5,1.,1.5,2.,2.5,3.,3.5]}
NAMES=tuple(FEATURES)+("predicted_gpa",)

def labels_for(name):
    if name=="Absences":return ["0–4","5–9","10–14","15–19","20–24","25–29"]
    if name=="StudyTimeWeekly":return ["0–<5","5–<10","10–<15","15–20"]
    if name=="predicted_gpa":return [f"{i/2:.1f}–{(i+1)/2:.1f}" for i in range(8)]
    lo,hi=CATEGORICAL[name]
    return [str(i) for i in range(lo,hi+1)]

def bucket(name,value):
    return bisect.bisect_right(CUTS[name],value) if name in CUTS else int(value)-CATEGORICAL[name][0]

def distributions(rows,bundle):
    counts={name:[0]*len(labels_for(name)) for name in NAMES}
    points=[]
    for row in rows:
        for name in FEATURES:counts[name][bucket(name,row[name])]+=1
        point=clip(predict(bundle["model"],row));points.append(point)
        counts["predicted_gpa"][bucket("predicted_gpa",point)]+=1
    return counts,points

def make_reference(data,release):
    manifest,research,bundle=load_release(release)
    rows,quality=load_dataset(data)
    if quality["sha256"]!=manifest["dataset_sha256"]:
        raise ValueError("Reference dataset does not match the release fingerprint")
    counts,_=distributions(rows,bundle)
    return {"schema_version":1,"release_id":manifest["release_id"],"dataset_sha256":quality["sha256"],
            "n":len(rows),"distributions":{name:{"labels":labels_for(name),"counts":counts[name]} for name in NAMES},
            "performance_reference":{"mae":research["audit"]["overall"]["clipped"]["mae"],
                                     "coverage":research["audit"]["overall"]["coverage"],
                                     "source":"V4 outer-fold development diagnostics (not the final serving model's independent test)"},
            "scope":"Historical development distribution; not a representative production population."}

def validate_reference(ref,manifest):
    if (ref["schema_version"]!=1 or ref["release_id"]!=manifest["release_id"] or
        ref["dataset_sha256"]!=manifest["dataset_sha256"]):
        raise ValueError("Monitoring reference is incompatible with serving release")
    if ref["n"]<MIN_BATCH or set(ref["distributions"])!=set(NAMES):
        raise ValueError("Invalid reference dimensions")
    for name,v in ref["distributions"].items():
        if (v["labels"]!=labels_for(name) or len(v["counts"])!=len(v["labels"]) or
            any(type(c) is not int or c<0 for c in v["counts"]) or sum(v["counts"])!=ref["n"]):
            raise ValueError("Invalid reference histogram")
    p=ref["performance_reference"]
    if not 0<=p["mae"]<=4 or not 0<=p["coverage"]<=1:raise ValueError("Invalid performance baseline")

def divergence(reference,current):
    """PSI and Jensen-Shannon divergence; additive 0.5 smoothing."""
    if len(reference)!=len(current) or not reference or sum(reference)==0 or sum(current)==0:
        raise ValueError("Two nonempty aligned histograms required")
    if any(x<0 for x in list(reference)+list(current)):raise ValueError("Negative histogram count")
    k=len(reference)
    p=[(c+.5)/(sum(reference)+.5*k) for c in reference]
    q=[(c+.5)/(sum(current)+.5*k) for c in current]
    mid=[(a+b)/2 for a,b in zip(p,q)]
    psi=sum((b-a)*math.log(b/a) for a,b in zip(p,q))
    js=.5*(sum(a*math.log2(a/m) for a,m in zip(p,mid))+sum(b*math.log2(b/m) for b,m in zip(q,mid)))
    return {"psi":max(0.,psi),"js_divergence":max(0.,js)}

def parse_rows(records,labeled):
    valid=[];invalid=0;received=0
    for raw in records:
        received+=1
        try:
            expected=set(FEATURES)|({"GPA"} if labeled else set())
            if not isinstance(raw,dict) or set(raw)!=expected:raise ValueError("Unexpected fields")
            values={k:float(raw[k]) for k in FEATURES}
            validate_profile(values)
            if labeled:
                actual=float(raw["GPA"])
                if not math.isfinite(actual) or not 0<=actual<=4:raise ValueError("Invalid outcome")
                values["GPA"]=actual
            valid.append(values)
        except (ValueError,TypeError,OverflowError,KeyError):invalid+=1
    return valid,{"received":received,"valid":len(valid),"invalid":invalid,"labeled":labeled,"schema_error":False}

def read_batch(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        header=reader.fieldnames or []
        labeled="GPA" in header
        expected=set(FEATURES)|({"GPA"} if labeled else set())
        if len(header)!=len(set(header)) or set(header)!=expected:
            return [],{"received":0,"valid":0,"invalid":0,"labeled":False,"schema_error":True}
        return parse_rows(reader,labeled)

def alert(level,code,message,feature=None):
    result={"severity":level,"code":code,"message":message}
    if feature:result["feature"]=feature
    return result

def monitor(reference,manifest,bundle,rows,quality):
    validate_reference(reference,manifest)
    alerts=[]
    report={"release_id":manifest["release_id"],"reference_sha256":sha256(canonical(reference)),
            "batch_quality":quality,"drift":{},"performance":None,"alerts":alerts,
            "policy":{"min_valid_batch":MIN_BATCH,"psi_warning":PSI_WARNING,"psi_critical":PSI_CRITICAL,
                      "invalid_critical_fraction":INVALID_CRITICAL,"mae_warning_increase":MAE_WARNING_INCREASE,
                      "mae_critical_increase":MAE_CRITICAL_INCREASE,"coverage_warning":COVERAGE_WARNING,
                      "coverage_critical":COVERAGE_CRITICAL},
            "scope":"Heuristic monitoring diagnostics; drift is not a causal claim or proof of model failure."}
    n=quality["received"]
    if quality["schema_error"]:
        alerts.append(alert("critical","schema_error","Batch header does not match approved input contract"))
    if quality["invalid"]:
        fraction=quality["invalid"]/n
        level="critical" if fraction>=INVALID_CRITICAL else "warning"
        alerts.append(alert(level,"invalid_rows","Invalid rows excluded from model and drift calculations"))
    if len(rows)<MIN_BATCH:
        alerts.append(alert("warning","insufficient_batch","Too few valid observations for threshold-based drift or performance alerts"))
    else:
        counts,points=distributions(rows,bundle)
        for name in NAMES:
            expected=reference["distributions"][name]
            scores=divergence(expected["counts"],counts[name])
            report["drift"][name]={"labels":expected["labels"],"reference_counts":expected["counts"],
                                    "current_counts":counts[name],**scores}
            severity="critical" if scores["psi"]>=PSI_CRITICAL else "warning" if scores["psi"]>=PSI_WARNING else None
            if severity:
                alerts.append(alert(severity,"prediction_drift" if name=="predicted_gpa" else "feature_drift",
                                    "PSI crossed a configured heuristic threshold",name))
        if quality["labeled"]:
            actual=[row["GPA"] for row in rows]
            bounds=[interval(p,bundle["radius"]) for p in points]
            current=metrics(actual,points)
            current["coverage"]=st.fmean(lo<=y<=hi for y,(lo,hi) in zip(actual,bounds))
            current["mae_increase"]=current["mae"]-reference["performance_reference"]["mae"]
            current["reference_mae"]=reference["performance_reference"]["mae"]
            current["reference_coverage"]=reference["performance_reference"]["coverage"]
            report["performance"]=current
            if current["mae_increase"]>=MAE_WARNING_INCREASE:
                level="critical" if current["mae_increase"]>=MAE_CRITICAL_INCREASE else "warning"
                alerts.append(alert(level,"mae_degradation","Labeled batch MAE increased relative to development benchmark"))
            if current["coverage"]<COVERAGE_WARNING:
                level="critical" if current["coverage"]<COVERAGE_CRITICAL else "warning"
                alerts.append(alert(level,"coverage_degradation","Nominal interval coverage fell below the configured threshold"))
    level="critical" if any(a["severity"]=="critical" for a in alerts) else "warning" if alerts else "ok"
    report["status"]=level
    report["action"]="review_required" if alerts else "continue_monitoring"
    report["labels_required_for_performance"]=not quality["labeled"]
    report["retraining"]="No automatic retraining. Verify provenance, feature timing and independent labeled data; investigate alerts and require review/approval."
    return report

def demo(data,release,output):
    manifest,_,bundle=load_release(release)
    reference=make_reference(data,release)
    rows,_=load_dataset(data)
    original=[{**{k:r[k] for k in FEATURES},"GPA":r["GPA"]} for r in rows]
    covariate=[{**{k:r[k] for k in FEATURES},"StudyTimeWeekly":max(0.,r["StudyTimeWeekly"]-5),
                "Absences":min(29,r["Absences"]+10)} for r in rows]
    # Keep predictors fixed and alter the outcome only as a stress test.
    outcome=[{**r,"GPA":max(0.,r["GPA"]-.7)} for r in original]
    invalid=[{**r,"Absences":-1} if i%10==0 else r.copy() for i,r in enumerate(original)]
    specs=[("historical_replay",original,True,"Replays the already inspected dataset, not fresh validation."),
           ("synthetic_feature_shift",covariate,False,"Controlled absence/study changes; outcomes intentionally absent."),
           ("synthetic_outcome_shift",outcome,True,"Hypothetical recorded GPA reduced by 0.7 with predictors unchanged."),
           ("synthetic_invalid_rows",invalid,True,"Every tenth row has an impossible absence value.")]
    results={}
    for name,records,labeled,note in specs:
        valid,quality=parse_rows(records,labeled)
        results[name]={"description":note,**monitor(reference,manifest,bundle,valid,quality)}
    report={"reference":reference,"scenarios":results,
            "notice":"Controlled simulations against the original data; no evidence of actual production drift."}
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    (output/"monitoring.json").write_bytes(canonical(report))
    (output/"reference.json").write_bytes(canonical(reference))
    from .monitor_report import render
    render(report,output)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    init=sub.add_parser("init");init.add_argument("--data",default="student_performance.csv");init.add_argument("--release",default="artifacts/release");init.add_argument("--output",default="artifacts/monitor/reference.json")
    check=sub.add_parser("check");check.add_argument("--batch",required=True);check.add_argument("--reference",default="artifacts/monitor/reference.json");check.add_argument("--release",default="artifacts/release");check.add_argument("--output",default="artifacts/monitor/check.json");check.add_argument("--fail-on-critical",action="store_true")
    run=sub.add_parser("demo");run.add_argument("--data",default="student_performance.csv");run.add_argument("--release",default="artifacts/release");run.add_argument("--output",default="artifacts/monitor")
    args=p.parse_args()
    if args.command=="demo":
        report=demo(args.data,args.release,args.output)
        print(json.dumps({name:{"status":v["status"],"alerts":v["alerts"],"performance":v["performance"]} for name,v in report["scenarios"].items()},indent=2))
        return
    if args.command=="init":report=make_reference(args.data,args.release)
    else:
        manifest,_,bundle=load_release(args.release)
        ref=json.loads(Path(args.reference).read_text(encoding="utf-8"))
        rows,quality=read_batch(args.batch)
        report=monitor(ref,manifest,bundle,rows,quality)
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(canonical(report))
    print(json.dumps(report,indent=2))
    if args.command=="check" and args.fail_on_critical and report["status"]=="critical":raise SystemExit(2)

if __name__=="__main__":
    main()
