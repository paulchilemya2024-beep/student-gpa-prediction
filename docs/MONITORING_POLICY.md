# Model monitoring and retraining policy

This is a research demonstration, not an authorized system for real student decisions.

## Signals
- **Data quality:** reject unexpected headers, missing fields, invalid ranges and invalid GPA outcomes. Invalid rows are excluded; any invalid row triggers review, and an invalid fraction of 5% or more is critical.
- **Feature/output drift:** fixed-schema histograms, Population Stability Index (PSI) and Jensen-Shannon divergence. With at least 100 valid observations, PSI >= 0.10 warns and PSI >= 0.25 is critical. These are chosen heuristics, not universal cutoffs or hypothesis tests.
- **Outcomes:** compute MAE, RMSE, R², and interval coverage only for fully labeled approved batches. The V4 development MAE is the reference; an increase of 0.05 GPA points warns and 0.10 is critical. Coverage below 85% warns and below 80% is critical. These are illustrative thresholds and must be validated for any deployment.
- **Insufficient data:** fewer than 100 valid rows triggers a warning and suppresses threshold-based drift and outcome comparisons.
- **Service availability:** V6 exposes health, readiness and aggregate request metrics separately. They do not measure prediction quality.

## Review procedure
1. Record the release ID, reference checksum, batch aggregate diagnostics, and alert reason.
2. Check ingestion and feature timing; quarantine invalid data, correct the source, and do not silently fill incorrect observations.
3. Investigate whether drift represents a genuine population shift, a measurement change, small-sample variation, or leakage.
4. If labels are missing, collect approved independent outcomes before assessing performance. No automatic retraining from unlabeled drift.
5. Evaluate any challenger on an independent appropriate cohort with prespecified metrics, subgroup diagnostics and interval coverage. Review data rights and safeguards.
6. Require human approval before registering and releasing a challenger. Keep a prior verified artifact for rollback and monitor after release.

For the demo, alerts trigger `review_required`; no model is automatically retrained or deployed. Existing data is previously explored with unverified provenance. Aggregate diagnostics are not proof of fairness or causation. Never submit or publish identifiable student records. Do not use the model for consequential student decisions.
