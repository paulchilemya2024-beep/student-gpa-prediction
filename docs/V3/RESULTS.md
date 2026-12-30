# V3 model experimentation

Dataset: 2,392 observations; seed 42; 4 outer folds / 3 inner folds.

Previously inspected full dataset; new Python random folds, not identical to V1 sklearn split. Comparing outer results to choose a winner is exploratory, not independent final evaluation.

## Nested cross-validation results

The penalty grid is 0.001, 0.01, 0.05, 0.1 in the normalized objective (not sklearn Ridge alpha units). All variants use paired outer folds. Reported dispersion is sample SD across folds, not a confidence interval.

| Candidate | Mean MAE | Fold SD (MAE) | Mean RMSE | Mean R² | Outside [0,4] |
|---|---:|---:|---:|---:|---:|
| ridge/engineered | 0.1596 | 0.0042 | 0.1979 | 0.9531 | 9 |
| elastic_net/engineered | 0.1596 | 0.0040 | 0.1979 | 0.9531 | 9 |
| lasso/engineered | 0.1596 | 0.0039 | 0.1979 | 0.9531 | 8 |
| ridge/base | 0.1597 | 0.0042 | 0.1979 | 0.9531 | 9 |
| elastic_net/base | 0.1597 | 0.0041 | 0.1979 | 0.9531 | 8 |
| lasso/base | 0.1597 | 0.0040 | 0.1979 | 0.9531 | 8 |
| ridge/no_study | 0.2081 | 0.0030 | 0.2573 | 0.9208 | 1 |
| ridge/no_absences | 0.7470 | 0.0095 | 0.8718 | 0.0908 | 0 |
| dummy_mean | 0.7723 | 0.0123 | 0.9151 | -0.0012 | 0 |

**Selected exploratory development candidate:** ridge/engineered.
Selection across the outer results is not an unbiased final estimate for the selected model. A fresh cohort is needed. Out-of-range predictions are counted, not silently clipped.

![Feature ablation](ablation.svg)

## Ridge feature ablation

All ablation variants independently tune alpha on the same inner splits. Every derived term involving the removed variable is also removed. The comparison is predictive, not causal.

| Removed or changed information | MAE difference vs engineered Ridge |
|---|---:|
| base | +0.0001 |
| no_absences | +0.5875 |
| no_study | +0.0486 |

Positive differences mean higher error after removing information. A large absence ablation gap is consistent with strong dataset dependence on attendance, but could reflect dataset construction or leakage.

Engineered Ridge changes mean MAE by -0.000091 GPA points relative to base Ridge. Compare this difference with the fold dispersion before claiming an improvement. The more complex feature set is not automatically preferable.

## Learning curve

![Learning curve](learning_curve.svg)

| Training fraction | Mean sample size | Training MAE | Outer validation MAE |
|---|---:|---:|---:|
| 25% | 448 | 0.1549 | 0.1625 |
| 50% | 897 | 0.1578 | 0.1620 |
| 100% | 1794 | 0.1591 | 0.1610 |

The learning curve uses a fixed engineered Ridge model (alpha 0.01), not a newly selected model per fraction. V1 and V3 splits and feature sets differ. No external evaluation or causal interpretation is claimed.

Run: `python -m gpa_predictor.experiments --output artifacts/v3`. Model JSON is a generated local artifact, not checked into the public repository.
