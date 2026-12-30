"""V3: dependency-free nested CV, regularization and feature ablation.

All observations are previously explored development data, not an independent test.
The loss is SSE/(2*n) + alpha * ((1-ratio)*||w||^2/2 + ratio*||w||_1).
"""
import argparse
import json
import math
import random
import statistics as st
from pathlib import Path

from .data import CATEGORICAL, CATEGORICAL_FEATURES, load_dataset

SEED = 42
OUTER_FOLDS = 4
INNER_FOLDS = 3
ALPHAS = (.001, .01, .05, .1)
RATIOS = {"ridge": 0., "lasso": 1., "elastic_net": .5}
VARIANTS = {
    "base": tuple(RATIOS),
    "engineered": tuple(RATIOS),
    "no_absences": ("ridge",),
    "no_study": ("ridge",),
}

def feature_values(row, variant):
    """Known-schema one-hot encoding plus deterministic, row-local interactions."""
    if variant not in VARIANTS:
        raise ValueError("Unknown feature variant")
    study, absence = row["StudyTimeWeekly"], row["Absences"]
    values = {"study": study, "absences": absence}
    for name in CATEGORICAL_FEATURES:
        lo, hi = CATEGORICAL[name]
        for level in range(lo+1,hi+1):
            values[f"{name}_{level}"] = float(row[name] == level)
    if variant != "base":
        values.update(study_squared=study**2, absences_squared=absence**2,
                      study_x_absences=study*absence,
                      study_x_tutoring=study*row["Tutoring"],
                      multiple_activities=float(sum(row[k] for k in ("Sports","Music","Volunteering","Extracurricular"))>=2))
    if variant == "no_absences":
        values = {k:v for k,v in values.items() if "absences" not in k}
    if variant == "no_study":
        values = {k:v for k,v in values.items() if "study" not in k}
    return values

def split_folds(indices, k, seed):
    if k < 2 or len(indices) < k or len(set(indices)) != len(indices):
        raise ValueError("Unique indices and at least k observations required")
    shuffled = list(indices)
    random.Random(seed).shuffle(shuffled)
    parts = [shuffled[i::k] for i in range(k)]
    return [(sorted(v for j,part in enumerate(parts) if j!=i for v in part),
             sorted(parts[i])) for i in range(k)]

def fit_design(rows, indices, variant):
    """Fit scaling and sufficient statistics using only training indices."""
    vectors = [feature_values(rows[i],variant) for i in indices]
    names = list(vectors[0])
    cols = list(zip(*(list(v.values()) for v in vectors)))
    means = [st.fmean(c) for c in cols]
    scales = [math.sqrt(st.fmean((v-m)**2 for v in c)) or 1. for c,m in zip(cols,means)]
    z = [[(v-m)/s for v in c] for c,m,s in zip(cols,means,scales)]
    y = [rows[i]["GPA"] for i in indices]
    intercept = st.fmean(y)
    yc = [v-intercept for v in y]
    n = len(y)
    gram = [[0.]*len(z) for _ in z]
    for j,c in enumerate(z):
        for k in range(j+1):
            gram[j][k] = gram[k][j] = sum(a*b for a,b in zip(c,z[k]))/n
    xy = [sum(a*b for a,b in zip(c,yc))/n for c in z]
    return {"names":names,"means":means,"scales":scales,
            "intercept":intercept,"gram":gram,"xy":xy,"variant":variant}

def soft_threshold(value, penalty):
    return math.copysign(max(abs(value)-penalty,0.),value)

def solve(design, alpha, ratio, tolerance=1e-6, max_sweeps=20000):
    """Coordinate descent on standardized design using cached Gram matrix."""
    if alpha <= 0 or not 0 <= ratio <= 1:
        raise ValueError("Positive alpha and ratio in [0,1] required")
    gram, xy = design["gram"],design["xy"]
    w = [0.]*len(xy)
    residual = list(xy)
    for iteration in range(1,max_sweeps+1):
        largest=0.
        for j in range(len(w)):
            denom=gram[j][j]+alpha*(1-ratio)
            if not denom:
                continue
            updated=soft_threshold(residual[j]+gram[j][j]*w[j],alpha*ratio)/denom
            delta=updated-w[j]
            if delta:
                w[j]=updated
                residual=[r-g*delta for r,g in zip(residual,gram[j])]
                largest=max(largest,abs(delta))
        # Check first-order optimality, including the L1 subgradient at zero.
        if largest < tolerance or iteration % 20 == 0:
            gradient = [r-alpha*(1-ratio)*v for r,v in zip(residual,w)]
            violation = max(abs(g-alpha*ratio*math.copysign(1.,v)) if v else
                            max(abs(g)-alpha*ratio,0.) for g,v in zip(gradient,w))
            if violation > tolerance:
                continue
            model={k:design[k] for k in ("names","means","scales","intercept","variant")}
            return {**model,"weights":w,"alpha":alpha,"l1_ratio":ratio,"sweeps":iteration,"kkt_max_violation":violation}
    raise RuntimeError(f"Coordinate descent did not converge: alpha={alpha}, ratio={ratio}")

def predict(model, row):
    raw=feature_values(row,model["variant"])
    return model["intercept"] + sum(w*(raw[k]-m)/s for k,m,s,w in
          zip(model["names"],model["means"],model["scales"],model["weights"]))

def metrics(y,p):
    errors=[a-b for a,b in zip(y,p)]
    if not errors or len(y)!=len(p):
        raise ValueError("Aligned nonempty predictions required")
    mean=st.fmean(y)
    total=sum((v-mean)**2 for v in y)
    mse=st.fmean(e*e for e in errors)
    return {"mae":st.fmean(abs(e) for e in errors),"rmse":math.sqrt(mse),
            "r2":1-sum(e*e for e in errors)/total if total else None,
            "out_of_range":sum(v<0 or v>4 for v in p)}

def evaluate(rows, indices, model):
    return metrics([rows[i]["GPA"] for i in indices],[predict(model,rows[i]) for i in indices])

def tune(rows, indices, variant, families, alphas, k, seed):
    losses={(family,alpha):[] for family in families for alpha in alphas}
    for fit,valid in split_folds(indices,k,seed):
        design=fit_design(rows,fit,variant)
        for family in families:
            for alpha in alphas:
                model=solve(design,alpha,RATIOS[family])
                losses[family,alpha].append(evaluate(rows,valid,model)["mae"])
    return {family:min(alphas,key=lambda alpha:(st.fmean(losses[family,alpha]),alpha))
            for family in families}

def summarize(folds):
    summary={metric:{"mean":st.fmean([v[metric] for v in folds]),
                     "sd":st.stdev([v[metric] for v in folds])}
             for metric in ("mae","rmse")}
    valid=[v["r2"] for v in folds if v["r2"] is not None]
    summary["r2"]={"mean":st.fmean(valid),"sd":st.stdev(valid) if len(valid)>1 else None} if valid else None
    summary["out_of_range_total"]=sum(v["out_of_range"] for v in folds)
    return summary

def experiments(rows,quality,outer=OUTER_FOLDS,inner=INNER_FOLDS,alphas=ALPHAS,seed=SEED):
    indices=list(range(len(rows)))
    all_folds={"dummy_mean":[]}
    curve={str(frac):[] for frac in (.25,.5,1.)}
    for fold,(train,valid) in enumerate(split_folds(indices,outer,seed)):
        y=[rows[i]["GPA"] for i in valid]
        base=st.fmean(rows[i]["GPA"] for i in train)
        all_folds["dummy_mean"].append({**metrics(y,[base]*len(y)),"fold":fold})
        for variant,families in VARIANTS.items():
            chosen=tune(rows,train,variant,families,alphas,inner,seed+fold+1)
            design=fit_design(rows,train,variant)
            for family,alpha in chosen.items():
                model=solve(design,alpha,RATIOS[family])
                all_folds.setdefault(f"{family}/{variant}",[]).append({
                    **evaluate(rows,valid,model),"alpha":alpha,"fold":fold,
                    "feature_count":len(model["names"]),"sweeps":model["sweeps"],
                    "kkt_max_violation":model["kkt_max_violation"]})
        ordered=train.copy()
        random.Random(seed+100+fold).shuffle(ordered)
        for frac in (.25,.5,1.):
            sample=ordered[:max(2,round(len(train)*frac))]
            model=solve(fit_design(rows,sample,"engineered"),.01,0.)
            curve[str(frac)].append({"n_train":len(sample),"train_mae":evaluate(rows,sample,model)["mae"],
                                    "validation_mae":evaluate(rows,valid,model)["mae"]})
    result={name:{"summary":summarize(folds),"folds":folds} for name,folds in all_folds.items()}
    winner=min(result,key=lambda name:result[name]["summary"]["mae"]["mean"])
    if winner=="dummy_mean":
        final={"kind":"dummy_mean","intercept":st.fmean(r["GPA"] for r in rows)}
    else:
        family,variant=winner.split("/")
        alpha=tune(rows,indices,variant,(family,),alphas,inner,seed+500)[family]
        final={"kind":"regularized_linear",**solve(fit_design(rows,indices,variant),alpha,RATIOS[family])}
    reference=result["ridge/engineered"]["summary"]["mae"]["mean"]
    ablation={variant:result[f"ridge/{variant}"]["summary"]["mae"]["mean"]-reference
              for variant in ("base","no_absences","no_study")}
    report={
        "data":quality,"seed":seed,"outer_folds":outer,"inner_folds":inner,"alpha_grid":list(alphas),
        "objective":"SSE/(2*n) + alpha*((1-l1_ratio)*L2_squared/2 + l1_ratio*L1)",
        "selection":"Inner CV MAE tunes within each outer training fold; outer folds evaluate each variant.",
        "scope":"Previously inspected full dataset; new Python random folds, not identical to V1 sklearn split. Comparing outer results to choose a winner is exploratory, not independent final evaluation.",
        "results":result,"selected_development_candidate":winner,"ridge_ablation_mae_delta":ablation,
        "learning_curve":{"fixed_estimator":"ridge/engineered; alpha=0.01", "points":[
            {"fraction":float(frac),"mean_n_train":st.fmean(v["n_train"] for v in vals),
             "train_mae":st.fmean(v["train_mae"] for v in vals),
             "validation_mae":st.fmean(v["validation_mae"] for v in vals)} for frac,vals in curve.items()]},
    }
    return report,final

def write_report(report,model,output):
    from .experiment_report import render
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    (output/"experiments.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (output/"model.json").write_text(json.dumps(model,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    render(report,output)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",default="student_performance.csv")
    parser.add_argument("--output",default="artifacts/v3")
    args=parser.parse_args()
    rows,quality=load_dataset(args.data)
    report,model=experiments(rows,quality)
    write_report(report,model,args.output)
    print(json.dumps({name:v["summary"] for name,v in report["results"].items()},indent=2))
    print("Selected exploratory candidate:",report["selected_development_candidate"])

if __name__=="__main__":
    main()
