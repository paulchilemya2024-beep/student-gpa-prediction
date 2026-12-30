"""Optional nested CV comparison of nonlinear model families (Python 3.12)."""
import argparse
import json
from pathlib import Path

import numpy as np
import sklearn
import xgboost
import catboost
from catboost import CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .data import load_dataset
from .experiments import feature_values, metrics, split_folds, summarize, SEED, OUTER_FOLDS, INNER_FOLDS

def candidates():
    return {
        "hist_gradient_boosting": (HistGradientBoostingRegressor(random_state=SEED),
          {"model__max_iter":[100,200],"model__max_leaf_nodes":[7,15]}),
        "random_forest": (RandomForestRegressor(n_estimators=150,random_state=SEED,n_jobs=1),
          {"model__max_depth":[5,10],"model__min_samples_leaf":[2,5]}),
        "xgboost": (XGBRegressor(objective="reg:squarederror",random_state=SEED,n_jobs=1,
                                  tree_method="hist",verbosity=0,n_estimators=150),
          {"model__max_depth":[2,4],"model__learning_rate":[.03,.1]}),
        "catboost": (CatBoostRegressor(iterations=150,random_seed=SEED,verbose=False,
                                       thread_count=1,allow_writing_files=False),
          {"model__depth":[3,5],"model__learning_rate":[.03,.1]}),
    }

def run(data):
    rows,quality=load_dataset(data)
    # Features are row-local, schema-declared and target-free. Scaling is fitted
    # inside each inner fold. Match the core experiment's outer/inner indices.
    X=np.array([list(feature_values(r,"engineered").values()) for r in rows],dtype=float)
    y=np.array([r["GPA"] for r in rows],dtype=float)
    results={name:[] for name in candidates()}
    for fold,(train,valid) in enumerate(split_folds(list(range(len(rows))),OUTER_FOLDS,SEED)):
        position={idx:pos for pos,idx in enumerate(train)}
        inner=[([position[i] for i in t],[position[i] for i in v])
               for t,v in split_folds(train,INNER_FOLDS,SEED+fold+1)]
        for name,(estimator,grid) in candidates().items():
            pipe=Pipeline([("scale",StandardScaler()),("model",estimator)])
            search=GridSearchCV(pipe,grid,scoring="neg_mean_absolute_error",cv=inner,
                                n_jobs=1,error_score="raise",refit=True)
            search.fit(X[train],y[train])
            results[name].append({**metrics(y[valid].tolist(),search.predict(X[valid]).tolist()),
                                  "fold":fold,"params":search.best_params_,
                                  "inner_mae":-float(search.best_score_)})
    return {"data":quality,"seed":SEED,"outer_folds":OUTER_FOLDS,"inner_folds":INNER_FOLDS,
            "variant":"engineered","scope":"Previously inspected development data, not external validation.",
            "versions":{"numpy":np.__version__,"sklearn":sklearn.__version__,"xgboost":xgboost.__version__,"catboost":catboost.__version__},
            "results":{name:{"folds":folds,"summary":summarize(folds)} for name,folds in results.items()}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default="student_performance.csv")
    p.add_argument("--output",type=Path,default=Path("artifacts/v3-advanced.json"))
    args=p.parse_args()
    result=run(args.data)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({n:v["summary"] for n,v in result["results"].items()},indent=2))

if __name__=="__main__":
    main()
