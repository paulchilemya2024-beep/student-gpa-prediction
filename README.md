# student-gpa-prediction
Predicting student GPA from academic, behavioral, and support features using Ridge regression, gradient boosting, and random forests on 2,392 records.

# Student GPA Prediction

Exploratory analysis, model comparison, and error diagnostics for predicting student **GPA** (`0.0–4.0` scale) using `student_performance.csv` (`2,392` rows, `0` missing values) in `student.ipynb`.

## Dataset & Feature Setup
- **Target:** `GPA`
- **Excluded columns:** `StudentID` (identifier) and `GradeClass` (target/grading bucket leakage)
- **Features (`20` after encoding):** Continuous features (`Age`, `StudyTimeWeekly`, `Absences`) plus one-hot encoded categorical variables (`Gender`, `Ethnicity`, `ParentalEducation`, `ParentalSupport`, `Tutoring`, `Extracurricular`, `Sports`, `Music`, `Volunteering` with `drop_first=True`)
- **Split:** `80/20` train/test split (`1,913` training rows, `479` test rows, `random_state=42`)

## Model Results (Test Set, `n = 479`)

| Model | Test RMSE | Test MAE | Test $R^2$ |
| :--- | :---: | :---: | :---: |
| `Ridge` (`alpha=1.0`) | **0.1965** | **0.1551** | **0.9533** |
| `HistGradientBoostingRegressor` (`max_iter=200`) | 0.2262 | 0.1786 | 0.9381 |
| `RandomForestRegressor` (`n_estimators=200`) | 0.2641 | 0.2049 | 0.9156 |

## Key Takeaways
- **`Ridge` performed best across all metrics:** Smooth, additive linear relationships—led by strong negative correlation with `Absences` (`-0.9193`) alongside positive effects from `ParentalSupport`, `Tutoring`, `StudyTimeWeekly`, and extracurricular participation—outperformed tree ensembles on this dataset.
- **Residual & error check:** Predictions track the `y = x` diagonal closely with residuals centered near `0`, while larger misses appear near the `0.0` GPA floor (such as a student with `23` absences and `19.52` weekly study hours where actual GPA was `0.1898` vs. predicted `1.0719`).
- **Saved artifact:** Best model exported via `joblib` to `ridge_gpa_model.joblib`.

## Files
- `student.ipynb` — Data exploration, preprocessing, model training, evaluation, plots, and error analysis
- `ridge_gpa_model.joblib` — Saved `Ridge` regression model (`alpha=1.0`)

## V1 - reproducible data science foundation

The original notebook, dataset and saved Ridge artifact remain unchanged. The results above describe the original notebook, not the new V1 feature set or validation protocol.

V1 adds schema validation, an explicit feature contract, a preprocessing-and-model pipeline, a mean baseline, five-fold model comparison on the historical training partition, and a development holdout report. The model excludes StudentID, GradeClass, Age, Gender and Ethnicity; GPA is the target, never a predictor. This changes the feature set, so the old metrics are not directly comparable. An independent final test set is still needed. See the [dataset card](docs/DATA_CARD.md) and [learning guide](docs/V1_LEARNING.md).

### Run locally (Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m gpa_predictor.data --output artifacts/data_quality.json
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m gpa_predictor.train --output artifacts
```

Outputs: aggregate data quality JSON, a training report with fold metrics and package versions, and a complete fitted `gpa_pipeline.joblib` artifact. Generated artifacts are ignored by Git; CI uploads the aggregate reports. Load only trusted Joblib files. This is research software, not a student decision-making system.

## V2 - exploratory statistical research

[Read the complete statistical report and charts](docs/V2/RESULTS.md) and the [V2 learning guide](docs/V2_LEARNING.md).

V2 adds reproducible descriptive analysis, paired and group-based permutation tests, bootstrap percentile confidence intervals, effect sizes, Holm correction and a descriptive partial correlation. It uses previously explored data, not an independent confirmatory sample. The code is dependency-free; no predictions or original dataset rows are exported by the research report.

```powershell
python -m unittest discover -s tests -p test_statistics.py -v
python -m gpa_predictor.statistics --output artifacts/statistics
```

The checked-in report is a verified aggregate snapshot of the original dataset (2,392 observations). It includes five SVG visualizations and an aggregate JSON file for reproducibility. V1 model performance remains a separate validation task.

## V3 - nested cross-validation and feature experimentation

[Read the verified core experiment results and charts](docs/V3/RESULTS.md) and the [V3 learning guide](docs/V3_LEARNING.md).

V3 adds a dependency-free implementation of Ridge, Lasso and Elastic Net, standardized inside each training fold; nested cross-validation; feature interactions and nonlinear terms; attendance/study ablations; a dummy baseline; and training-size learning curves. The previous data, notebook, V1/V2 results, and model artifact are unchanged. The new random folds are not the V1 split; the full dataset was previously explored, so this is development evidence only.

```powershell
python -m unittest discover -s tests -p test_experiments.py -v
python -m gpa_predictor.experiments --output artifacts/v3
```

The core command creates an aggregate JSON report, Markdown, two charts and a portable JSON model (locally generated, not committed). An optional nonlinear nested comparison uses the same outer folds and tunes HistGradientBoosting, Random Forest, XGBoost and CatBoost using a grid of settings. Install these dependencies under Python 3.12:

```powershell
python -m pip install -r requirements-advanced.txt
python -m gpa_predictor.advanced --output artifacts/v3-advanced.json
```

The optional advanced experiment has not been executed in the local dependency-free environment. It can also run via the manual Actions workflow input `run_advanced`. No advanced model scores are claimed until it runs.

## V4 - explainability, fairness diagnostics and uncertainty

[Read the V4 audit report](docs/V4/RESULTS.md), [model card](docs/MODEL_CARD.md) and [V4 learning guide](docs/V4_LEARNING.md).

The selected V3 Ridge feature set now has exact additive explanations, validation-only raw-feature permutation importance, GPA bounds, split-conformal prediction intervals, and demographic error/coverage diagnostics. Proper training, calibration and outer validation are disjoint within each fold. The prior full-dataset exploration means this remains development evidence, not independent evaluation. Group codes are audit-only, and small groups have metrics suppressed.

```powershell
python -m unittest discover -s tests -p test_audit.py -v
python -m gpa_predictor.audit --output artifacts/v4
```

No external libraries are needed for V4. The generated calibrated model JSON remains local; the checked-in audit contains aggregate metrics and a manually specified synthetic example, never individual observed predictions. The strict prediction input contract and explanation function provide a foundation for the next interactive dashboard. Do not use the model for consequential student decisions.

## V5 - Interactive research dashboard and SQL analytics

Run locally with Python 3.12 or newer (no third-party packages needed):

```powershell
python -m gpa_predictor.dashboard
```

Open http://127.0.0.1:8765. Explore SQLite aggregations, scenario predictions from the actual calibrated V4 model, model comparison, feature ablation, learning curves and subgroup audit charts. Use only fictional profiles; this is a local research demonstration, not a decision tool. The server verifies dataset fingerprints and the V4 calibration snapshot before serving. See [V5 learning guide](docs/V5_LEARNING.md).

Test: `python -m unittest discover -s tests -p test_dashboard.py -v`.

## V6 - Versioned inference service and container packaging

Build a reproducible verified release and serve it without retraining at startup:

```powershell
python -m gpa_predictor.release --output artifacts/release
python -m gpa_predictor.service --release artifacts/release
``

Open http://127.0.0.1:8765. The service adds versioned prediction, model metadata, readiness, health and Prometheus-format operational metrics. See [V6 learning guide](docs/V6_LEARNING.md) for API endpoints, deployment design and security limitations.

Container (Docker Desktop must be running):

```powershell
docker compose config
docker compose up --build
``

The multi-stage container serves the model and aggregate research only, without copying the CSV into its runtime stage. Waitress is used in the container; the dependency-free development server remains available locally. Docker Compose binds the service to loopback. This is not a public production service. The local release and HTTP serving tests passed; the V6 GitHub Actions run also built the container and verified readiness, prediction and metrics.

## V7 — Monitoring, drift detection and retraining policy

Read the [verified monitoring stress-test report](docs/V7/RESULTS.md), [V7 learning guide](docs/V7_LEARNING.md), [monitoring policy](docs/MONITORING_POLICY.md) and [architecture overview](docs/ARCHITECTURE.md).

```powershell
python -m gpa_predictor.release
python -m gpa_predictor.monitor demo
```

V7 monitors schema quality, feature and output drift (PSI and Jensen-Shannon divergence), labeled MAE/coverage degradation and alert thresholds. Four reproducible stress tests include a historical replay and controlled synthetic input, outcome and invalid-row perturbations. No real production shift is claimed. A compatible release-bound reference and aggregate reports are generated locally; the monitor does not retain inference requests or automatically retrain. Use `python -m gpa_predictor.monitor init` then `python -m gpa_predictor.monitor check --batch examples/fictional_batch.csv` to exercise the batch contract (the small example intentionally triggers the insufficient-sample warning).

The seven-version research lifecycle is implemented. Remaining limitations include unverified dataset provenance, lack of external validation, optional XGBoost/CatBoost experiments not yet run, and local-only serving. The monitoring stage uses the existing V6 release protocol.
