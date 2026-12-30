# Dataset card

- File: `student_performance.csv` (original, unchanged).
- Observations: 2,392 rows, 15 columns; one row per unique identifier.
- Target: GPA, continuous, 0 to 4.
- Population: records describe ages 15 to 18; school, region, dates and sampling procedure are not documented in the existing repository.
- Source, collection method, generation process, consent, and redistribution license: unverified. Do not assume this is real-world or representative data; verify provenance before wider reuse.
- Field ranges are dataset-specific observed coding, not universal student constraints. The units and meaning of coded categories should be confirmed from a source codebook.

| Variable | Range / code | Role in V1 |
|---|---|---|
| StudentID | positive integer | identifier only |
| GPA | 0–4 | target |
| GradeClass | 0–4 | excluded; may directly encode GPA |
| Age | 15–18 | excluded demographic field |
| Gender | 0–1 | excluded demographic field |
| Ethnicity | 0–3 | excluded demographic field |
| ParentalEducation | 0–4 | categorical predictor |
| ParentalSupport | 0–4 | categorical predictor |
| StudyTimeWeekly | 0–20 | numeric predictor |
| Absences | 0–29 | numeric predictor |
| Tutoring, Extracurricular, Sports, Music, Volunteering | 0–1 each | categorical predictors |

No identifiable records should be added to the public repository. Do not use the model to make consequential decisions about students. Removing demographic fields does not establish fairness; other variables can act as proxies. Associations are not causal effects. Feature timing is not documented, so this is a retrospective prediction exercise, not a validated early-warning system.
