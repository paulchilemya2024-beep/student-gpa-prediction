# V7 learning guide — monitoring the data science lifecycle

## Why monitoring matters

Training performance is a snapshot. The distribution of data can shift, measurements can change, or the relationship between predictors and outcomes can change. Monitoring distinguishes data quality, feature drift, prediction drift and labeled performance deterioration.

Population Stability Index compares two distributions over fixed bins: sum((q-p) * ln(q/p)). We add 0.5 to every bin count for smoothing and normalize. PSI is zero for identical distributions and increases with disparity; 0.10 and 0.25 are explicitly configured operational heuristics. Jensen-Shannon divergence compares distributions symmetrically on a bounded base-2 scale. Neither proves a causal change.

If input distributions drift, predictions may drift, but we cannot infer accuracy without actual outcomes. If outcomes change while inputs stay fixed, input drift can be zero while MAE worsens. A minimum batch size avoids issuing threshold-based alerts from very small batches.

## Reproduce the monitoring demo

```powershell
python -m gpa_predictor.release
python -m gpa_predictor.monitor demo
```

The four scenarios replay historical development data, simulate feature shift without labels, simulate outcome deterioration, and inject invalid values. They are deliberate stress tests, not actual population changes. Read the [results](V7/RESULTS.md).

## Check an approved fictional batch

```powershell
python -m gpa_predictor.monitor init
python -m gpa_predictor.monitor check --batch path/to/fictional_batch.csv
```

The CSV must contain exactly the nine raw predictive columns defined in DATA_CARD.md (optionally GPA for every row). Do not include student identifiers or demographic fields. Reports contain only aggregates, counts and alerts. For controlled automation, --fail-on-critical returns exit code 2. The reference is bound to the V6 serving release ID and dataset fingerprint; build a new reference for a new validated release.

Read the [monitoring policy](MONITORING_POLICY.md) for review and retraining gates. The release serving protocol remains V6; V7 adds a separate offline monitoring stage to avoid automatically retaining individual serving requests.
