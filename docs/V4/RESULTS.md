# V4 responsible AI audit

Dataset: 2,392 rows; 4 outer validation folds.

Previously explored development data. Cross-fitted diagnostic estimates, not external validation or guarantees for real students.

## Bounded regression and uncertainty

| Metric | Raw | Clipped to 0–4 |
|---|---:|---:|
| MAE | 0.1597 | 0.1593 |
| RMSE | 0.1982 | 0.1979 |
| Out-of-range predictions | 10 | 0 |

Nominal split-conformal coverage: **90%**. Empirical development coverage: **89.26%**. Mean interval width: **0.628 GPA points**.

For each outer fold, alpha is selected and the model fitted on the proper-training subset. Calibration residuals are then computed separately, using clipped point predictions. The finite-sample order statistic is used to form intervals, intersected with the known GPA range. Neither calibration labels nor outer validation labels are used for fitting.

| Fold | Proper training n | Calibration n | Validation n | Radius | Coverage |
|---|---:|---:|---:|---:|---:|
| 1 | 1435 | 359 | 598 | 0.3182 | 90.80% |
| 2 | 1435 | 359 | 598 | 0.3004 | 85.12% |
| 3 | 1435 | 359 | 598 | 0.3309 | 90.80% |
| 4 | 1435 | 359 | 598 | 0.3144 | 90.30% |

## Model behavior and importance

![Permutation importance](importance.svg)

Permutation importance measures the increase in clipped validation MAE when one raw input is shuffled and all derived features are rebuilt. The result is model-specific and can be distorted by dependent features. Five repeats per fold are averaged; positive values indicate predictive reliance.

| Feature | Mean increase in MAE |
|---|---:|
| Absences | +0.8139 |
| ParentalSupport | +0.0900 |
| StudyTimeWeekly | +0.0832 |
| Tutoring | +0.0453 |
| Extracurricular | +0.0321 |
| Sports | +0.0288 |
| Music | +0.0118 |
| Volunteering | -0.0000 |
| ParentalEducation | -0.0004 |

## Subgroup diagnostics

Groups with fewer than 30 observations have metrics suppressed. Labels are raw codes, not inferred identities. Signed error is predicted minus actual GPA; positive means overprediction. Coverage is marginal overall, not guaranteed across subgroups.

![Demographic coverage](coverage.svg)

| Audit field | Code | n | MAE | Signed error | Coverage | Interval width |
|---|---|---:|---:|---:|---:|---:|
| Age | 15 | 630 | 0.1702 | +0.0003 | 85.87% | 0.628 |
| Age | 16 | 593 | 0.1535 | -0.0144 | 89.38% | 0.627 |
| Age | 17 | 587 | 0.1513 | -0.0050 | 91.48% | 0.626 |
| Age | 18 | 582 | 0.1613 | +0.0162 | 90.55% | 0.629 |
| Ethnicity | 0 | 1207 | 0.1579 | +0.0030 | 89.98% | 0.628 |
| Ethnicity | 1 | 493 | 0.1614 | -0.0072 | 87.83% | 0.627 |
| Ethnicity | 2 | 470 | 0.1611 | -0.0041 | 88.51% | 0.627 |
| Ethnicity | 3 | 222 | 0.1580 | +0.0001 | 90.09% | 0.628 |
| Gender | 0 | 1170 | 0.1580 | +0.0066 | 89.32% | 0.628 |
| Gender | 1 | 1222 | 0.1604 | -0.0079 | 89.20% | 0.627 |
| Gender × Ethnicity | 0 × 0 | 592 | 0.1527 | +0.0093 | 91.22% | 0.628 |
| Gender × Ethnicity | 0 × 1 | 251 | 0.1676 | -0.0013 | 85.66% | 0.630 |
| Gender × Ethnicity | 0 × 2 | 225 | 0.1520 | +0.0043 | 89.33% | 0.624 |
| Gender × Ethnicity | 0 × 3 | 102 | 0.1788 | +0.0161 | 87.25% | 0.626 |
| Gender × Ethnicity | 1 × 0 | 615 | 0.1629 | -0.0030 | 88.78% | 0.627 |
| Gender × Ethnicity | 1 × 1 | 242 | 0.1549 | -0.0134 | 90.08% | 0.624 |
| Gender × Ethnicity | 1 × 2 | 245 | 0.1693 | -0.0118 | 87.76% | 0.630 |
| Gender × Ethnicity | 1 × 3 | 120 | 0.1404 | -0.0134 | 92.50% | 0.629 |

Between-group ranges (reported groups only):

| Audit field | MAE range | Coverage range |
|---|---:|---:|
| Age | 0.0188 | 5.61 percentage points |
| Ethnicity | 0.0034 | 2.26 percentage points |
| Gender | 0.0024 | 0.12 percentage points |
| Gender × Ethnicity | 0.0384 | 6.84 percentage points |

## Synthetic individual explanation

This example is a manually specified fictitious input, not a row from the dataset. The separate final development fit uses its own calibration split; its performance on a new cohort is unverified.

Study hours: 12.0; absences: 8; tutoring code: 1; all remaining inputs are recorded in audit.json.

**Prediction: 2.976 GPA; nominal 90% interval [2.663, 3.289].**

Baseline (proper-training mean): 1.9205. Contributions are exact linear terms relative to the training feature means. They sum to the raw prediction with the baseline; clipping adjustment is separate.

![Synthetic contribution explanation](synthetic_contributions.svg)

| Transformed feature | Additive contribution (GPA points) |
|---|---:|
| absences | +0.6412 |
| ParentalSupport_3 | +0.3317 |
| Tutoring_1 | +0.1677 |
| Extracurricular_1 | +0.1049 |
| ParentalSupport_2 | -0.0966 |
| ParentalSupport_4 | -0.0674 |
| study | +0.0656 |
| Sports_1 | -0.0544 |
| multiple_activities | +0.0338 |
| ParentalSupport_1 | -0.0330 |
| Music_1 | -0.0242 |
| Volunteering_1 | -0.0234 |
| study_x_tutoring | +0.0088 |
| ParentalEducation_1 | +0.0051 |
| study_x_absences | -0.0026 |
| absences_squared | -0.0014 |
| ParentalEducation_3 | +0.0014 |
| study_squared | -0.0011 |
| ParentalEducation_2 | -0.0005 |
| ParentalEducation_4 | -0.0004 |
| Clipping adjustment | +0.0000 |

Raw prediction: 2.9759; displayed prediction: 2.9759.

## Limitations and intended use

- Split conformal assumes exchangeability and offers marginal, not individual or group-conditional coverage under the method's assumptions. Model-family selection used previously explored data, so report coverage is not an independent empirical guarantee.
- Demographic codes are audit-only, definitions unverified; exclusion does not remove proxies. Group gaps are descriptive, not proof of discrimination or fairness.
- Permutation breaks joint feature relationships; importance and centered additive contributions describe the fitted model, not the effect of changing student behavior.
- Point clipping enforces the known 0–4 GPA range but does not correct data leakage or target bias.
- Source, feature timing, sampling and external validity remain unknown. Do not use for access, placement, discipline or other consequential student decisions.

No individual observed records are exported. Reproduce: `python -m gpa_predictor.audit --output artifacts/v4`. The generated calibration bundle remains a local artifact, not an externally validated production model.
