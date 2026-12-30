"""V4: cross-fitted responsible regression and split-conformal intervals.

No row-level predictions or demographics are included in exported reports.
All results are development evidence from previously inspected data.
"""
import argparse
import json
import math
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

from .data import FEATURES, SCHEMA, DataValidationError, load_dataset
from .experiments import (ALPHAS, INNER_FOLDS, OUTER_FOLDS, SEED, feature_values,
                          fit_design, metrics, predict, solve, split_folds, tune)

MIS_COVERAGE = .10
MIN_GROUP = 30
REPEATS = 5
MODEL_VARIANT = "engineered"

SYNTHETIC_PROFILE = {
    "StudyTimeWeekly": 12., "Absences": 8, "ParentalEducation": 2,
    "ParentalSupport": 3, "Tutoring": 1, "Extracurricular": 1,
    "Sports": 0, "Music": 0, "Volunteering": 1,
}

def clip(value):
    return min(4.,max(0.,value))

def calibration_radius(scores, miscoverage=MIS_COVERAGE):
    """Finite-sample split-conformal order statistic; no interpolation."""
    if not 0 < miscoverage < 1 or not scores or any(not math.isfinite(v) or v < 0 for v in scores):
        raise ValueError("Invalid calibration scores or miscoverage")
    rank = math.ceil((len(scores)+1)*(1-miscoverage))
    if rank > len(scores):
        raise ValueError("Calibration sample too small for finite requested coverage")
    return sorted(scores)[rank-1]

def interval(estimate, radius):
    if not math.isfinite(estimate) or not math.isfinite(radius) or radius < 0:
        raise ValueError("Invalid estimate or radius")
    center=clip(estimate)
    return (max(0.,center-radius),min(4.,center+radius))

def validate_profile(profile):
    if not isinstance(profile,dict) or set(profile)!=set(FEATURES):
        raise DataValidationError("Exactly the nine predictive fields are required")
    for key in FEATURES:
        value=profile[key]
        lo,hi,is_integer=SCHEMA[key]
        if (isinstance(value,bool) or not isinstance(value,(float,int)) or
            value<lo or value>hi or not math.isfinite(value) or
            (is_integer and value!=int(value))):
            raise DataValidationError(f"{key} violates the prediction input schema")
    return {key:profile[key] for key in FEATURES}

def contributions(model, profile):
    """Exact centered linear decomposition over transformed features, not causal SHAP."""
    x=feature_values(profile,model["variant"])
    return {k:w*(x[k]-m)/s for k,m,s,w in
            zip(model["names"],model["means"],model["scales"],model["weights"])}

def explain(bundle, profile):
    profile=validate_profile(profile)
    model=bundle["model"]
    terms=contributions(model,profile)
    raw=model["intercept"]+sum(terms.values())
    point=clip(raw)
    lo,hi=interval(point,bundle["radius"])
    return {"baseline":model["intercept"],"contributions":terms,
            "raw_prediction":raw,"clipping_adjustment":point-raw,
            "prediction":point,"interval":[lo,hi],"nominal_coverage":1-bundle["miscoverage"],
            "notice":"Development estimate, not a causal claim or student decision tool."}

def fit_calibrated(rows, development, seed, miscoverage=MIS_COVERAGE, inner=INNER_FOLDS, alphas=ALPHAS):
    # The first of five splits is a deterministic calibration split. Only the
    # proper-training subset participates in scaling, fitting and alpha tuning.
    proper,calibration=split_folds(development,5,seed)[0]
    alpha=tune(rows,proper,MODEL_VARIANT,("ridge",),alphas,inner,seed+1)["ridge"]
    model=solve(fit_design(rows,proper,MODEL_VARIANT),alpha,0.)
    residuals=[abs(rows[i]["GPA"]-clip(predict(model,rows[i]))) for i in calibration]
    radius=calibration_radius(residuals,miscoverage)
    return {"model":model,"radius":radius,"miscoverage":miscoverage,
            "proper_training_n":len(proper),"calibration_n":len(calibration)},proper,calibration

def group_metrics(actual,raw,points,bounds):
    return {
        "n":len(actual), "raw":metrics(actual,raw), "clipped":metrics(actual,points),
        "signed_error":st.fmean(p-y for p,y in zip(points,actual)),
        "mean_actual":st.fmean(actual),"mean_predicted":st.fmean(points),
        "coverage":st.fmean(lo<=y<=hi for y,(lo,hi) in zip(actual,bounds)),
        "mean_interval_width":st.fmean(hi-lo for lo,hi in bounds),
    }

def subgroup_audit(records, min_n=MIN_GROUP):
    groups=defaultdict(list)
    for rec in records:
        for name in ("Gender","Ethnicity","Age"):
            groups[(name,str(rec[name]))].append(rec)
        groups[("Gender × Ethnicity",f"{rec['Gender']} × {rec['Ethnicity']}")].append(rec)
    result={}
    for (dimension,label),subset in sorted(groups.items()):
        if len(subset)<min_n:
            summary={"n":len(subset),"suppressed":True}
        else:
            summary={"suppressed":False,**group_metrics(
                [r["actual"] for r in subset],[r["raw"] for r in subset],
                [r["point"] for r in subset],[r["bounds"] for r in subset])}
        result.setdefault(dimension,{})[label]=summary
    gaps={}
    for dimension,by_group in result.items():
        visible=[v for v in by_group.values() if not v["suppressed"]]
        if len(visible)>=2:
            mae=[v["clipped"]["mae"] for v in visible]
            coverage=[v["coverage"] for v in visible]
            gaps[dimension]={"mae_max_minus_min":max(mae)-min(mae),
                             "coverage_max_minus_min":max(coverage)-min(coverage),
                             "reported_groups":len(visible)}
    return result,gaps

def permutation_importance(model,rows,valid,seed,repeats=REPEATS):
    """Shuffle raw predictors on outer validation only, then rebuild interactions."""
    rng=random.Random(seed)
    baseline=st.fmean(abs(rows[i]["GPA"]-clip(predict(model,rows[i]))) for i in valid)
    result={}
    for feature in FEATURES:
        values=[]
        for _ in range(repeats):
            shuffled=[rows[i][feature] for i in valid]
            rng.shuffle(shuffled)
            errors=[]
            for i,value in zip(valid,shuffled):
                modified={**rows[i],feature:value}
                errors.append(abs(rows[i]["GPA"]-clip(predict(model,modified))))
            values.append(st.fmean(errors)-baseline)
        result[feature]=values
    return result

def audit(rows,quality,outer=OUTER_FOLDS,inner=INNER_FOLDS,alphas=ALPHAS,
          seed=SEED,repeats=REPEATS,min_group=MIN_GROUP):
    if repeats<1 or min_group<1:
        raise ValueError("Positive repetitions and group threshold required")
    records=[]
    fold_reports=[]
    all_importance=defaultdict(list)
    global_contrib=defaultdict(list)
    for fold,(development,valid) in enumerate(split_folds(list(range(len(rows))),outer,seed)):
        bundle,proper,cal=fit_calibrated(rows,development,seed+100+fold,inner=inner,alphas=alphas)
        if set(proper)&set(cal) or (set(proper)|set(cal))&set(valid):
            raise RuntimeError("Unexpected overlap among proper training, calibration and validation")
        model=bundle["model"]
        temporary=[]
        for i in valid:
            row=rows[i]
            raw=predict(model,row)
            point=clip(raw)
            bounds=interval(point,bundle["radius"])
            rec={**{k:row[k] for k in ("Age","Gender","Ethnicity")},
                 "actual":row["GPA"],"raw":raw,"point":point,"bounds":bounds}
            records.append(rec); temporary.append(rec)
            for feature,value in contributions(model,row).items():
                global_contrib[feature].append(abs(value))
        for name,values in permutation_importance(model,rows,valid,seed+200+fold,repeats).items():
            all_importance[name].append(st.fmean(values))
        fold_reports.append({"fold":fold,"proper_training_n":len(proper),"calibration_n":len(cal),
            "validation_n":len(valid),"alpha":model["alpha"],"radius":bundle["radius"],
            "metrics":group_metrics([r["actual"] for r in temporary],[r["raw"] for r in temporary],
                                    [r["point"] for r in temporary],[r["bounds"] for r in temporary])})
    overall=group_metrics([r["actual"] for r in records],[r["raw"] for r in records],
                          [r["point"] for r in records],[r["bounds"] for r in records])
    groups,gaps=subgroup_audit(records,min_group)
    # A separate final development fit for interactive research. Its calibration
    # is never merged into the fit. Its future coverage is not independently tested.
    final,_,_=fit_calibrated(rows,list(range(len(rows))),seed+900,inner=inner,alphas=alphas)
    final["schema_version"]="0.4.0"
    final["data_sha256"]=quality["sha256"]
    report={
        "data":quality,"seed":seed,"outer_folds":outer,"inner_folds":inner,
        "nominal_coverage":1-MIS_COVERAGE,"model_variant":MODEL_VARIANT,
        "scope":"Previously explored development data. Cross-fitted diagnostic estimates, not external validation or guarantees for real students.",
        "overall":overall,"folds":fold_reports,"groups":groups,"group_gaps":gaps,
        "minimum_group_n":min_group,"permutation_repeats":repeats,
        "permutation_importance":{name:{"mean_mae_increase":st.fmean(vals),
                                        "fold_mean_values":vals}
                                  for name,vals in all_importance.items()},
        "mean_absolute_contributions":{name:st.fmean(vals) for name,vals in global_contrib.items()},
        "synthetic_example":{"profile":SYNTHETIC_PROFILE,"explanation":explain(final,SYNTHETIC_PROFILE)},
        "final_development_fit":{"proper_training_n":final["proper_training_n"],
                                 "calibration_n":final["calibration_n"],"radius":final["radius"],
                                 "alpha":final["model"]["alpha"]},
        "limitations":[
            "Split conformal assumes exchangeability and offers marginal, not individual or group-conditional coverage under the method's assumptions. Model-family selection used previously explored data, so report coverage is not an independent empirical guarantee.",
            "Demographic codes are audit-only, definitions unverified; exclusion does not remove proxies. Group gaps are descriptive, not proof of discrimination or fairness.",
            "Permutation breaks joint feature relationships; importance and centered additive contributions describe the fitted model, not the effect of changing student behavior.",
            "Point clipping enforces the known 0–4 GPA range but does not correct data leakage or target bias.",
            "Source, feature timing, sampling and external validity remain unknown. Do not use for access, placement, discipline or other consequential student decisions.",
        ]
    }
    return report,final

def write_report(report,bundle,output):
    from .audit_report import render
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    (output/"audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (output/"calibrated_model.json").write_text(json.dumps(bundle,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    render(report,output)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",default="student_performance.csv")
    parser.add_argument("--output",default="artifacts/v4")
    args=parser.parse_args()
    rows,quality=load_dataset(args.data)
    report,bundle=audit(rows,quality)
    write_report(report,bundle,args.output)
    print(json.dumps({"overall":report["overall"],"group_gaps":report["group_gaps"],
                      "final_development_fit":report["final_development_fit"]},indent=2))

if __name__=="__main__":
    main()
