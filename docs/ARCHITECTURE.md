# Student GPA Predictor — end-to-end research architecture

```mermaid
flowchart TD
  A[Original student performance CSV] --> B[V1 schema validation]
  B --> C[V2 statistical research]
  B --> D[V3 nested CV and ablation]
  D --> E[V4 calibration and audit]
  C --> F[V5 SQL and research dashboard]
  E --> F
  E --> G[V6 release build and checksum]
  F --> G
  G --> H[Versioned serving API and local container]
  H --> I[Operational request metrics]
  G --> J[V7 release-bound monitoring reference]
  K[Approved offline batch] --> L[Batch quality and drift checks]
  J --> L
  L --> M[Aggregate alerts and human review]
  M -. Independent data and approved challenger .-> D
```

| Stage | Evidence |
|---|---|
| V1 | Validated dataset, model pipeline, reproducibility contract |
| V2 | Permutation tests, bootstrap intervals, effect sizes, descriptive graphs |
| V3 | Nested CV, regularization from scratch, ablation, learning curves |
| V4 | Bounded predictions, exact explanations, conformal intervals, subgroup diagnostics |
| V5 | SQLite aggregation and a scenario dashboard with actual model inference |
| V6 | Content-derived release, versioned API, health/metrics, container CI |
| V7 | Release-specific drift reference, offline labeled/unlabeled checks, stress tests and human review policy |

See the [dataset card](DATA_CARD.md), [model card](MODEL_CARD.md) and [monitoring policy](MONITORING_POLICY.md). The original dataset, notebook and serialized original model are retained. Each version is additive.

The application is a portfolio research demonstration, not a validated student decision system. Data source, category meanings and timing are unverified. Independent external testing and appropriate authorization are prerequisites for any real deployment. Optional nonlinear comparisons have been implemented but not executed here.
