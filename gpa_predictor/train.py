"""Train reproducible, leakage-resistant development benchmarks."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import (CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET,
                   load_dataset)

SEED = 42

def make_pipeline(estimator):
    preprocessing = ColumnTransformer([
        ("numeric", StandardScaler(), list(NUMERIC_FEATURES)),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         list(CATEGORICAL_FEATURES)),
    ], remainder="drop")
    return Pipeline([("preprocess", preprocessing), ("regressor", estimator)])

def model_candidates():
    return {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "ridge": Ridge(alpha=1.0),
        "hist_gradient_boosting": HistGradientBoostingRegressor(max_iter=200, random_state=SEED),
        "random_forest": RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=1),
    }

def split_data(frame):
    # Keep the original notebook's 80/20 random split for continuity.
    # This historical holdout is already known, NOT a fresh independent test.
    return train_test_split(frame[list(FEATURES)], frame[TARGET],
                            test_size=0.2, random_state=SEED)

def train(data_path, output_dir):
    rows, quality = load_dataset(data_path)
    frame = pd.DataFrame(rows)
    X_train, X_holdout, y_train, y_holdout = split_data(frame)
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {"mae": "neg_mean_absolute_error",
               "rmse": "neg_root_mean_squared_error", "r2": "r2"}
    results = {}
    pipelines = {}
    for name, estimator in model_candidates().items():
        pipeline = make_pipeline(estimator)
        folds = cross_validate(pipeline, X_train, y_train, cv=cv,
                               scoring=scoring, error_score="raise", n_jobs=1)
        results[name] = {}
        for metric in scoring:
            values = folds[f"test_{metric}"]
            if metric != "r2":
                values = -values
            results[name][metric] = {
                "mean": float(np.mean(values)), "std": float(np.std(values)),
                "folds": [float(v) for v in values],
            }
        pipelines[name] = pipeline
    best = min(results, key=lambda name: results[name]["mae"]["mean"])
    fitted = pipelines[best].fit(X_train, y_train)
    pred = fitted.predict(X_holdout)
    report = {
        "data_quality": quality,
        "seed": SEED, "training_rows": len(X_train), "historical_holdout_rows": len(X_holdout),
        "selection_metric": "lowest mean five-fold CV MAE on training data only",
        "cross_validation": results, "selected_model": best,
        "historical_holdout": {
            "mae": float(mean_absolute_error(y_holdout, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_holdout, pred))),
            "r2": float(r2_score(y_holdout, pred)),
            "out_of_range_predictions": int(np.sum((pred < 0) | (pred > 4))),
            "interpretation": "Previously inspected benchmark, not independent final validation.",
        },
        "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__, "joblib": joblib.__version__},
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted, output / "gpa_pipeline.joblib")
    (output / "training_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="student_performance.csv")
    parser.add_argument("--output", default="artifacts")
    args = parser.parse_args()
    print(json.dumps(train(args.data, args.output), indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
