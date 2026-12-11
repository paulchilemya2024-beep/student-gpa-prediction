# student-gpa-prediction
Predicting student GPA from academic, behavioral, and support features using Ridge regression, gradient boosting, and random forests on 2,392 records.

# Student GPA Prediction

Exploratory analysis, model comparison, and error diagnostics for predicting student **GPA** (`0.0–4.0` scale) using `student_performance.csv` (`2,392` rows, `0` missing values) in `student.ipynb`.

## Dataset & Feature Setup
- **Target:** `GPA`
- **Excluded columns:** `StudentID` (identifier) and `GradeClass` (target/grading bucket leakage)
- **Features (`20` after encoding):** Continuous features (`Age`, `StudyTimeWeekly`, `Absences`) plus one-hot encoded categorical variables (`Gender`, `Ethnicity`, `ParentalEducation`, `ParentalSupport`, `Tutoring`, `Extracurricular`, `Sports`, `Music`, `Volunteering` with `drop_first=True`)
- **Split:** `80/20` train/test split (`1,913` training rows, `479` test rows, `random_state=42`)

## Model Results (Test Set, `n = 479`)

| Model | Test RMSE | Test MAE | Test $R^2$ |
| :--- | :---: | :---: | :---: |
| `Ridge` (`alpha=1.0`) | **0.1965** | **0.1551** | **0.9533** |
| `HistGradientBoostingRegressor` (`max_iter=200`) | 0.2262 | 0.1786 | 0.9381 |
| `RandomForestRegressor` (`n_estimators=200`) | 0.2641 | 0.2049 | 0.9156 |

## Key Takeaways
- **`Ridge` performed best across all metrics:** Smooth, additive linear relationships—led by strong negative correlation with `Absences` (`-0.9193`) alongside positive effects from `ParentalSupport`, `Tutoring`, `StudyTimeWeekly`, and extracurricular participation—outperformed tree ensembles on this dataset.
- **Residual & error check:** Predictions track the `y = x` diagonal closely with residuals centered near `0`, while larger misses appear near the `0.0` GPA floor (such as a student with `23` absences and `19.52` weekly study hours where actual GPA was `0.1898` vs. predicted `1.0719`).
- **Saved artifact:** Best model exported via `joblib` to `ridge_gpa_model.joblib`.

## Files
- `student.ipynb` — Data exploration, preprocessing, model training, evaluation, plots, and error analysis
- `ridge_gpa_model.joblib` — Saved `Ridge` regression model (`alpha=1.0`)
