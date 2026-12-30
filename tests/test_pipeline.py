import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from gpa_predictor.data import FEATURES, load_dataset
from gpa_predictor.train import make_pipeline, split_data

class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows, _ = load_dataset(Path(__file__).resolve().parents[1] / "student_performance.csv")
        cls.frame = pd.DataFrame(rows)

    def test_split_is_deterministic_and_disjoint(self):
        x1, x2, y1, y2 = split_data(self.frame)
        self.assertEqual((len(x1), len(x2)), (1913, 479))
        self.assertEqual(list(x1.columns), list(FEATURES))
        self.assertFalse(set(x1.index) & set(x2.index))
        self.assertEqual(list(x1.index), list(split_data(self.frame)[0].index))

    def test_training_only_scaling_and_serialized_predictions(self):
        x_train, x_holdout, y_train, _ = split_data(self.frame)
        pipeline = make_pipeline(Ridge(alpha=1.0)).fit(x_train, y_train)
        numeric_scaler = pipeline.named_steps["preprocess"].named_transformers_["numeric"]
        np.testing.assert_allclose(numeric_scaler.mean_,
                                   x_train[["StudyTimeWeekly", "Absences"]].mean())
        sample = x_holdout.iloc[:10]
        preds = pipeline.predict(sample)
        self.assertTrue(np.isfinite(preds).all())
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "model.joblib"
            joblib.dump(pipeline, file)
            np.testing.assert_allclose(joblib.load(file).predict(sample), preds)

    def test_unseen_valid_category(self):
        x_train, x_holdout, y_train, _ = split_data(self.frame)
        keep = x_train["ParentalSupport"] != 4
        pipeline = make_pipeline(Ridge()).fit(x_train.loc[keep], y_train.loc[keep])
        sample = x_holdout.iloc[:1].copy()
        sample["ParentalSupport"] = 4
        self.assertTrue(np.isfinite(pipeline.predict(sample)).all())

if __name__ == "__main__":
    unittest.main()
