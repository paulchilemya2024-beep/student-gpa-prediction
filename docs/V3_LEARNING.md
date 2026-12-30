# V3 learning guide: feature engineering and model experimentation

## Feature engineering
A feature is a measurable input to a model. An interaction represents a combination such as study time multiplied by absences. Squared terms let a linear model express curvature. A multiple-activities flag indicates two or more of four coded binary fields without adding an exactly redundant sum. These are predictive hypotheses, not interventions; raw code meanings still need verification. No transformation includes GPA, ID, GradeClass, or the excluded demographic fields.

## Regularization
The objective is half mean squared residual error plus a penalty. Ridge (L2) shrinks coefficients; Lasso (L1) can set coefficients to zero; Elastic Net combines both. Standardize using the training fold only so the penalty does not unfairly favor variables with large numeric ranges. The normalized strength alpha used here is not directly comparable to scikit-learn Ridge alpha. Coordinate descent updates one coefficient at a time; the solver uses cached sufficient statistics and checks first-order optimality (KKT residual) and fails rather than hiding nonconvergence.

## Nested cross-validation
The outer four folds measure each candidate's development performance. Inside each outer training partition, three additional folds choose alpha by mean MAE. Only then is the chosen configuration refitted on that outer training partition and evaluated on its outer validation partition. This prevents directly tuning on outer validation data. The dataset has already been inspected, and selecting a winner across the outer results still creates selection optimism; an external cohort is necessary.

## Ablation
Remove one group of information and retrain. The no-absences experiment removes the raw absence feature, its squared term and all absence interactions. Similarly, no-study removes study and its derived terms. Compare fold-aligned MAE. This evaluates predictive dependence, not causal effects.

## Learning curves
A learning curve compares training and validation error as training sample size grows. A persistent gap can suggest overfitting; high errors in both can suggest underfitting. V3 uses one fixed engineered Ridge setting and nested subsets of each outer training fold.

## Optional nonlinear comparison
The optional advanced script uses scikit-learn pipelines and XGBoost/CatBoost and performs inner grid search separately within the same outer folds. Its results remain unverified until the required packages are installed and the run completes. Use the same outer splits to compare metrics; do not treat a selected winner as an independent final result.

## Reproduce
Core (stdlib only): `python -m gpa_predictor.experiments --output artifacts/v3`.

Advanced (Python 3.12): install `requirements-advanced.txt` and run `python -m gpa_predictor.advanced --output artifacts/v3-advanced.json`.

Review the [V3 results](V3/RESULTS.md). Ask whether engineered features improved validation error, which feature group mattered most, which candidates overfit, and whether dataset construction explains the large dependence on attendance.
