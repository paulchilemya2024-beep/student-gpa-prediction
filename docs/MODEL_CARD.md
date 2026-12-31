# V4 model card - Student GPA Predictor

## Intended use
Educational research demonstration: retrospective GPA estimation, uncertainty communication and model diagnostics with the already explored repository dataset. Not approved for real-world student evaluation, admissions, financial aid, academic placement, discipline, intervention allocation, or other consequential decisions. Do not collect or publish identifiable student records.

## Model
Engineered Ridge regression with a fold-fitted standardized feature design. The model excludes StudentID, GradeClass, GPA, Age, Gender and Ethnicity as predictors (GPA is the training target). The nine raw input names and observed codebook ranges are documented in [dataset card](DATA_CARD.md). Feature interactions are row-local. The point estimate is clipped to the 0–4 scale; the raw estimate and correction remain available. Exact centered additive terms explain the linear model, not real-world causality.

## Evaluation
The V4 development protocol has four outer validation folds. Each outer training partition is split into proper training (1,435 records) and calibration (359); the outer validation partition has 598 records. Regularization tuning uses three inner folds within proper training. Each observation is evaluated once in outer validation; results describe the diagnostic protocol, not an independent test of a deployed artifact.

Verified development results on 2,392 records:
- Raw MAE: 0.15968; bounded MAE: 0.15925 GPA points.
- 10 raw predictions outside 0–4; zero bounded predictions outside the scale.
- Nominal 90% split-conformal intervals: empirical coverage 89.26%, mean width 0.628 GPA points.
- Demographic interval coverage ranges of 5.61 percentage points across age codes, 2.26 across ethnicity codes, 0.12 across gender codes, 6.84 across gender-by-ethnicity groups. These are descriptive and not proof of fairness.

See [V4 audit](V4/RESULTS.md) for counts, per-group errors, signed bias, coverage and fold-level results.

## Uncertainty
Absolute residuals on the disjoint calibration subset determine the finite-sample conformal radius. A separate final development bundle is trained on 1,913 records and calibrated on 479, with radius approximately 0.313 GPA points. No independent data validates this final bundle. Marginal conformal coverage relies on exchangeability and appropriate model-development separation, not individual or subgroup conditional guarantees.

## Limitations and risk
Dataset collection procedure, provenance, feature timing, category meanings, consent and redistribution license are not established. The observed strong attendance dependence may reflect construction or leakage. Demographic fields are audit-only but other fields can act as proxies. Group gaps, including intersectional differences, require investigation with appropriate fresh data. Point bounds do not resolve these issues. Do not interpret changes in predictions as intervention effects. Before real-world use, establish permission, reliable feature timing, independent external validation, subgroup reliability, oversight and an appropriate ethical review.
