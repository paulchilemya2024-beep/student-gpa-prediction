import json
import unittest
from pathlib import Path

from gpa_predictor.audit import (audit,calibration_radius,clip,contributions,explain,fit_calibrated,
    group_metrics,interval,subgroup_audit,validate_profile,SYNTHETIC_PROFILE)
from gpa_predictor.data import DataValidationError, load_dataset
from gpa_predictor.experiments import predict

class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.quality=load_dataset(Path(__file__).resolve().parents[1]/"student_performance.csv")

    def test_finite_sample_quantile(self):
        self.assertEqual(calibration_radius(list(range(1,10)),.2),8)
        with self.assertRaises(ValueError):calibration_radius([1,2],.1)
        with self.assertRaises(ValueError):calibration_radius([1,float("nan")],.3)

    def test_bounded_intervals(self):
        self.assertEqual(clip(-1),0)
        self.assertEqual(clip(5),4)
        self.assertEqual(interval(.1,.3),(0,.4))
        self.assertEqual(interval(3.9,.4),(3.5,4))
        with self.assertRaises(ValueError):interval(1,-1)

    def test_prediction_schema(self):
        self.assertEqual(validate_profile(SYNTHETIC_PROFILE),SYNTHETIC_PROFILE)
        for changes in ({"Gender":1},{"GPA":3},{"Absences":2.5},{"StudyTimeWeekly":float("nan")},{"Tutoring":True},{"Absences":10**400}):
            with self.subTest(changes=changes),self.assertRaises(DataValidationError):
                validate_profile({**SYNTHETIC_PROFILE,**changes})

    def test_disjoint_calibration_and_exact_explanation(self):
        development=list(range(450))
        bundle,proper,cal=fit_calibrated(self.rows,development,42,inner=2,alphas=(.01,))
        self.assertFalse(set(proper)&set(cal))
        self.assertEqual(set(proper)|set(cal),set(development))
        values=contributions(bundle["model"],SYNTHETIC_PROFILE)
        raw=predict(bundle["model"],SYNTHETIC_PROFILE)
        self.assertAlmostEqual(bundle["model"]["intercept"]+sum(values.values()),raw)
        e=explain(json.loads(json.dumps(bundle)),SYNTHETIC_PROFILE)
        self.assertAlmostEqual(e["baseline"]+sum(e["contributions"].values())+e["clipping_adjustment"],e["prediction"])
        self.assertLessEqual(e["interval"][0],e["prediction"])
        self.assertGreaterEqual(e["interval"][1],e["prediction"])

    def test_group_suppression_and_signed_bias(self):
        row={"Age":17,"Gender":0,"Ethnicity":1,"actual":1.,"raw":1.5,"point":1.5,"bounds":(1.,2.)}
        groups,_=subgroup_audit([row],min_n=2)
        self.assertTrue(groups["Gender"]["0"]["suppressed"])
        self.assertNotIn("clipped",groups["Gender"]["0"])
        metrics=group_metrics([1.,3.],[1.5,2.],[1.5,2.],[(1.,2.),(1.,3.)])
        self.assertAlmostEqual(metrics["signed_error"],-.25)
        self.assertEqual(metrics["coverage"],1.)

    def test_clipping_cannot_increase_absolute_error(self):
        for y in (0.,2.,4.):
            for raw in (-1.,1.,3.,5.):
                self.assertLessEqual(abs(y-clip(raw)),abs(y-raw))

    def test_smoke_audit(self):
        report,bundle=audit(self.rows[:200],self.quality,outer=2,inner=2,alphas=(.1,),repeats=1,min_group=10)
        self.assertEqual(report["overall"]["n"],200)
        self.assertEqual(report["overall"]["clipped"]["out_of_range"],0)
        self.assertEqual(len(report["folds"]),2)
        self.assertEqual(sum(f["validation_n"] for f in report["folds"]),200)
        self.assertTrue(0<=report["overall"]["coverage"]<=1)
        self.assertNotIn("records",report)
        self.assertGreater(bundle["radius"],0)
