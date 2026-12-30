# V1 learning guide: from notebook to reproducible research

## 1. Data quality
A schema is a contract specifying data columns, types and allowed values. Validation rejects invalid rows and duplicated identifiers rather than silently fixing them. A SHA-256 fingerprint identifies the exact dataset bytes used by a run.

## 2. Leakage and preprocessing
GradeClass may encode GPA, and StudentID is an identifier. Neither belongs in predictors. Age, gender and ethnicity are also excluded from the initial predictive feature set; future fairness analysis can use these for aggregate audits without assuming fairness.
Scaling makes numeric variables comparable for Ridge regularization. One-hot encoding avoids treating category codes as ranks. A scikit-learn Pipeline fits scaling and encoding *inside* each training fold and applies the same transformations to held-out records. It also saves preprocessing with the estimator.

## 3. Baselines and cross-validation
A mean predictor establishes a minimum benchmark. Five-fold cross-validation partitions only the historical training sample into five subsets. Each model trains on four subsets and validates on the remaining subset, five times. Compare mean MAE and fold-level dispersion. The model with lowest mean CV MAE is refitted on all training records. Only this selected model is evaluated against the historical holdout. Because the original notebook already inspected that holdout, the result is a development benchmark, not independent evidence of generalization. No new test data has been collected.

## 4. Metrics
MAE: average absolute error in GPA points. RMSE: square root of mean squared error; larger errors receive more weight. R²: fraction of variance explained relative to a mean baseline; it is not percentage accuracy and may be negative. The report counts predictions outside the GPA scale instead of silently clipping them.

## 5. Reproducibility
The same data fingerprint, seed, package versions, feature list, model settings and split procedure support repeatable experiments. Direct dependencies are pinned, but transitive dependencies and hardware can still introduce differences.

## 6. Next research questions
- Verify dataset provenance and investigate the unusually strong observed attendance/GPA association.
- Explore distributions, confounding, effect sizes and confidence intervals.
- Compare the V1 features to the original feature set with a properly planned ablation.
- Investigate fairness, external validity, and calibrated uncertainty before deployment.

Run the validator, unit tests and training pipeline with the commands in README. Inspect the JSON report and ask: Did the best model beat the dummy baseline? How much do its scores vary across folds? What does the historic holdout not establish?
