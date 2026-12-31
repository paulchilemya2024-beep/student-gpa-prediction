# V5 learning guide — analytics product and SQL

## Why build a dashboard?
A data scientist must communicate results in a form that a stakeholder can inspect. V5 connects aggregate evidence from V2/V3/V4 to a locally served web interface. The simulator calls the same V4 prediction and explanation function rather than duplicating the mathematics in JavaScript.

## SQL
SQLite runs in memory using a reduced schema (GPA, absences, study time, tutoring code, support code). It never stores student identifiers or demographics. The dashboard returns aggregated rows, not the observations.

Example query:
```sql
SELECT CAST(absences / 5 AS INTEGER) AS band,
       COUNT(*) AS n,
       AVG(gpa) AS mean_gpa
FROM observations
GROUP BY band
ORDER BY band;
```

GROUP BY creates absence bands, COUNT counts observations and AVG computes the average. The backend verifies that reports refer to the same dataset fingerprint. Group-by queries return attendance, study, tutoring and support summaries directly from the original data.

## Client and server
The HTML/CSS/JavaScript client sends a JSON profile to POST /api/predict. The Python server validates exactly the nine predictive fields, computes the calibrated GPA estimate and returns a prediction interval and exact additive terms. It does not accept age, gender, ethnicity, IDs or GPA. GET /api/research returns aggregate statistics and audit reports only. The browser never receives the CSV or raw model coefficients. No profiles are persisted.

## Run
From the repository root: `python -m gpa_predictor.dashboard`. Open http://127.0.0.1:8765 in a browser. The app rebuilds the final V4 calibrated model and verifies it matches the committed audit snapshot before rendering. No additional dependencies are needed. Press Ctrl+C to stop. Use `--port 8766` if needed.

The standard-library HTTP server is intentionally bound to loopback and is not production-grade. The model is a retrospective research demonstration; use fictional inputs only. The optional nonlinear comparison remains separate. In V6, a production API framework, containerization, security/reliability controls and automated deployment are natural next steps.
