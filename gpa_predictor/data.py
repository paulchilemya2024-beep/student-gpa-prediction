"""Validate the existing dataset without third-party dependencies."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

# Dataset-specific codebook. Values describe observed coding, not identities.
CATEGORICAL = {
    "Gender": (0, 1), "Ethnicity": (0, 3), "ParentalEducation": (0, 4),
    "Tutoring": (0, 1), "ParentalSupport": (0, 4),
    "Extracurricular": (0, 1), "Sports": (0, 1),
    "Music": (0, 1), "Volunteering": (0, 1), "GradeClass": (0, 4),
}
SCHEMA = {
    "StudentID": (1, None, True), "Age": (15, 18, True),
    "StudyTimeWeekly": (0, 20, False), "Absences": (0, 29, True),
    "GPA": (0, 4, False),
    **{name: (lo, hi, True) for name, (lo, hi) in CATEGORICAL.items()},
}
TARGET = "GPA"
EXCLUDED = ("StudentID", "GradeClass", "Gender", "Ethnicity", "Age")
NUMERIC_FEATURES = ("StudyTimeWeekly", "Absences")
CATEGORICAL_FEATURES = (
    "ParentalEducation", "ParentalSupport", "Tutoring",
    "Extracurricular", "Sports", "Music", "Volunteering",
)
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

class DataValidationError(ValueError):
    """Raised for malformed data; messages do not expose raw student values."""

def load_dataset(path):
    """Return validated numeric records and an aggregate data quality report."""
    raw = Path(path).read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    header = reader.fieldnames or []
    if len(header) != len(set(header)) or set(header) != set(SCHEMA):
        raise DataValidationError("CSV header must contain the 15 unique expected columns")
    records, seen_ids = [], set()
    for line, row in enumerate(reader, 2):
        if None in row or any(v is None or not v.strip() for v in row.values()):
            raise DataValidationError(f"Row {line}: missing value or malformed field count")
        clean = {}
        for name, (lo, hi, integer) in SCHEMA.items():
            try:
                value = float(row[name])
            except ValueError as exc:
                raise DataValidationError(f"Row {line}: {name} is not numeric") from exc
            if (not math.isfinite(value) or value < lo or
                (hi is not None and value > hi) or (integer and not value.is_integer())):
                raise DataValidationError(f"Row {line}: {name} violates the dataset schema")
            clean[name] = int(value) if integer else value
        if clean["StudentID"] in seen_ids:
            raise DataValidationError(f"Row {line}: duplicate student identifier")
        seen_ids.add(clean["StudentID"])
        records.append(clean)
    if not records:
        raise DataValidationError("Dataset is empty")
    summary = {
        "rows": len(records), "columns": len(header),
        "missing_values": 0, "duplicate_student_ids": 0,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "target": TARGET, "target_min": min(r[TARGET] for r in records),
        "target_max": max(r[TARGET] for r in records),
        "features": list(FEATURES), "excluded": list(EXCLUDED),
        "status": "passed",
    }
    return records, summary

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="student_performance.csv")
    parser.add_argument("--output", type=Path, help="Optional JSON report")
    args = parser.parse_args()
    _, report = load_dataset(args.data)
    result = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)

if __name__ == "__main__":
    main()
