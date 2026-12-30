import csv
import tempfile
import unittest
from pathlib import Path

from gpa_predictor.data import DataValidationError, FEATURES, SCHEMA, load_dataset

BASE = {name: lo for name, (lo, _, _) in SCHEMA.items()}
BASE.update(StudentID=1001, Age=17, GPA=3.1, StudyTimeWeekly=7.5)

class DataTests(unittest.TestCase):
    def write(self, rows, fields=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "data.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields or list(SCHEMA), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_valid_and_report(self):
        rows, report = load_dataset(self.write([BASE]))
        self.assertEqual(rows[0]["GPA"], 3.1)
        self.assertEqual(report["rows"], 1)
        self.assertEqual(report["status"], "passed")
        self.assertEqual(len(report["sha256"]), 64)

    def test_invalid_inputs(self):
        for field, value in [("GPA", 4.1), ("Age", 19), ("Absences", 1.5),
                             ("Tutoring", 2), ("GPA", "nan"), ("GPA", ""),
                             ("GPA", "invalid")]:
            with self.subTest(field=field, value=value):
                with self.assertRaises(DataValidationError):
                    load_dataset(self.write([{**BASE, field: value}]))

    def test_duplicate_ids(self):
        with self.assertRaisesRegex(DataValidationError, "duplicate"):
            load_dataset(self.write([BASE, BASE]))

    def test_missing_column(self):
        with self.assertRaisesRegex(DataValidationError, "header"):
            load_dataset(self.write([BASE], [k for k in SCHEMA if k != "GPA"]))

    def test_empty_dataset(self):
        with self.assertRaisesRegex(DataValidationError, "empty"):
            load_dataset(self.write([]))

    def test_exclusions(self):
        self.assertFalse({"StudentID", "GPA", "GradeClass", "Gender", "Ethnicity", "Age"} & set(FEATURES))

    def test_repository_dataset(self):
        records, report = load_dataset(Path(__file__).resolve().parents[1] / "student_performance.csv")
        self.assertEqual(len(records), 2392)
        self.assertEqual(report["missing_values"], 0)
        self.assertEqual(report["duplicate_student_ids"], 0)

if __name__ == "__main__":
    unittest.main()
