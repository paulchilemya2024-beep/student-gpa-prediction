# V4 learning guide: responsible AI

## Exact contributions and permutation importance

A standardized linear model predicts the training-target mean plus weighted centered features. For engineered Ridge, each contribution is the standardized feature value multiplied by its fitted coefficient. Summing the terms and baseline reconstructs the raw prediction; clipping adds a separate correction. This is exact additive model accounting, not causal SHAP. Dependencies between raw variables and constructed terms make attributions non-unique under different explanation methods.

Permutation importance perturbs one raw validation input at a time and recomputes every derived feature. A higher error after shuffling suggests the fitted model depends on that feature. Shuffles can create unrealistic input combinations, so these values describe the model under perturbation, not the effects of changing a student's behavior.

## Point bounds

When targets lie in [0,4], projecting an out-of-range point prediction to this interval cannot increase its absolute or squared error on a valid target. Compare paired raw and clipped metrics and count invalid predictions; do not hide the raw model's behavior.

## Split conformal prediction

1. Within each outer training partition, reserve calibration rows before tuning.
2. Tune alpha on proper-training folds, fit preprocessing and model only on proper training.
3. On calibration rows, compute absolute residuals for the bounded predictions.
4. For n calibration residuals and miscoverage alpha_c, take the sorted residual at rank ceil((n+1)*(1-alpha_c)) (one-indexed).
5. For a new point prediction, subtract/add this radius and intersect the interval with [0,4].

Under exchangeability and a properly separated calibration sample independent of model development, split conformal provides marginal finite-sample coverage for new exchangeable data. It does not promise a 90% conditional probability for one individual or coverage within every group. Here the dataset and family were previously inspected, so empirical coverage is only a development diagnostic. A separate final calibration fit produces the research bundle; outer-fold results do not validate the final artifact on a fresh cohort.

## Subgroup evaluation

Use age, gender, ethnicity and gender-by-ethnicity only to audit errors, never as predictors. Compare group-specific MAE, signed residuals, interval coverage and mean widths. Suppress metrics for groups below 30 and preserve coded labels. Unknown category meanings, nonrandom sampling and dependence constrain interpretation. Low gaps do not prove fairness; excluding demographic fields does not exclude proxy effects.

## Reproduce

`python -m unittest discover -s tests -p test_audit.py -v`

`python -m gpa_predictor.audit --output artifacts/v4`

See the [V4 results](V4/RESULTS.md). The aggregate report and synthetic example are safe to inspect without row-level exports. The local calibrated model bundle and strict nine-field inference function support the next dashboard phase. The model is not a validated real-world decision aid.
