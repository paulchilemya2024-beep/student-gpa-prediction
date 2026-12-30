import json
import unittest
from pathlib import Path

from gpa_predictor.data import load_dataset
from gpa_predictor.experiments import feature_values, split_folds, fit_design, solve, predict, metrics, experiments

class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows,quality=load_dataset(Path(__file__).resolve().parents[1]/"student_performance.csv")
        cls.rows,cls.quality=rows,quality

    def test_feature_ablation(self):
        row=self.rows[0]
        self.assertIn("study_x_absences",feature_values(row,"engineered"))
        self.assertFalse(any("absences" in k for k in feature_values(row,"no_absences")))
        self.assertFalse(any("study" in k for k in feature_values(row,"no_study")))
        self.assertFalse(any(k in feature_values(row,"engineered") for k in ("GPA","StudentID","GradeClass","Age","Gender","Ethnicity")))

    def test_folds(self):
        folds=split_folds(list(range(21)),4,42)
        self.assertEqual(folds,split_folds(list(range(21)),4,42))
        self.assertEqual(sorted(i for _,v in folds for i in v),list(range(21)))
        for t,v in folds:
            self.assertFalse(set(t)&set(v))

    def test_scaling_and_serialization(self):
        design=fit_design(self.rows,list(range(30)),"base")
        name=design["names"].index("study")
        self.assertAlmostEqual(design["means"][name],sum(r["StudyTimeWeekly"] for r in self.rows[:30])/30)
        model=solve(design,.1,0)
        self.assertAlmostEqual(predict(model,self.rows[31]),predict(json.loads(json.dumps(model)),self.rows[31]))

    def test_closed_form_known_design(self):
        # One standardized predictor with Gram=1 and X'y/n=2.
        design={"gram":[[1.]],"xy":[2.],"names":["study"],"means":[0.],"scales":[1.],
                "intercept":0.,"variant":"base"}
        ridge=solve(design,.5,0)
        self.assertAlmostEqual(ridge["weights"][0],2/1.5)
        self.assertLessEqual(ridge["kkt_max_violation"],1e-6)
        self.assertAlmostEqual(solve(design,.5,1)["weights"][0],1.5)
        self.assertAlmostEqual(solve(design,.5,.5)["weights"][0],1.75/1.25)

    def test_metrics(self):
        self.assertEqual(metrics([0.,2.],[0.,2.])["mae"],0)
        self.assertEqual(metrics([0.,2.],[0.,2.])["r2"],1)

    def test_smoke_nested_experiment(self):
        rows=self.rows[:100]
        r,m=experiments(rows,self.quality,outer=2,inner=2,alphas=(.1,))
        self.assertEqual(len(r["results"]),9)
        self.assertTrue(all(len(v["folds"])==2 for v in r["results"].values()))
        self.assertIn(r["selected_development_candidate"],r["results"])
        self.assertEqual(len(r["learning_curve"]["points"]),3)
