# V7 monitoring and stress tests

Controlled simulations against the original data; no evidence of actual production drift.

Release: `v0.6.0-4d4bda4c0b96`; reference rows: 2,392.

## Results

| Scenario | Valid rows | Status | Max input PSI | Prediction PSI | MAE | Interval coverage |
|---|---:|---|---:|---:|---:|---:|
| historical replay | 2,392 | ok | 0.000 | 0.000 | 0.1576 | 89.51% |
| synthetic feature shift | 2,392 | critical | 2.583 | 1.812 | No labels | — |
| synthetic outcome shift | 2,392 | critical | 0.000 | 0.000 | 0.6677 | 4.39% |
| synthetic invalid rows | 2,152 | critical | 0.000 | 0.000 | 0.1562 | 90.01% |

![Feature shift PSI](feature_shift.svg)

![Outcome stress test](outcome_shift.svg)

## Alerts and actions

### Historical Replay

Replays the already inspected dataset, not fresh validation.

- No configured alert crossed.

Action: continue_monitoring.

### Synthetic Feature Shift

Controlled absence/study changes; outcomes intentionally absent.

- **critical — feature_drift** (StudyTimeWeekly): PSI crossed a configured heuristic threshold
- **critical — feature_drift** (Absences): PSI crossed a configured heuristic threshold
- **critical — prediction_drift** (predicted_gpa): PSI crossed a configured heuristic threshold

Action: review_required.

### Synthetic Outcome Shift

Hypothetical recorded GPA reduced by 0.7 with predictors unchanged.

- **critical — mae_degradation**: Labeled batch MAE increased relative to development benchmark
- **critical — coverage_degradation**: Nominal interval coverage fell below the configured threshold

Action: review_required.

### Synthetic Invalid Rows

Every tenth row has an impossible absence value.

- **critical — invalid_rows**: Invalid rows excluded from model and drift calculations

Action: review_required.

## Interpretation

- Input or prediction drift can occur without known performance loss. The feature-shift simulation has no labels, so no MAE or coverage is reported.
- Outcome shift can degrade accuracy while predictor and prediction distributions stay unchanged. Outcome labels are needed to observe this.
- PSI uses fixed bins and 0.5-count smoothing. Warning and critical thresholds (0.10 and 0.25) are illustrative operational heuristics, not p-values. Jensen-Shannon divergence is also recorded.
- Labeled metrics compare against V4 cross-fitted development results, not an independent deployment benchmark.
- The replay uses data previously inspected and partly fitted; it is not a generalization test.
- Invalid rows are excluded and reported in aggregate; no raw profiles or student identifiers are exported.
- Never auto-retrain in response to an alert. Investigate, collect independent permitted labels, audit fairness and uncertainty, validate a challenger, approve and retain rollback artifacts.

See the [monitoring policy](../MONITORING_POLICY.md). Reproduce with `python -m gpa_predictor.release` then `python -m gpa_predictor.monitor demo`.
