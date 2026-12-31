import csv
import json
import tempfile
import unittest
from pathlib import Path

from gpa_predictor.data import FEATURES
from gpa_predictor.audit import SYNTHETIC_PROFILE
from gpa_predictor.release import build_release,load_release
from gpa_predictor.monitor import divergence,make_reference,monitor,parse_rows,read_batch,demo

ROOT=Path(__file__).resolve().parents[1]

class MonitorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.dir=Path(cls.tmp.name)
        cls.release=cls.dir/"release"
        build_release(cls.release)
        cls.manifest,_,cls.bundle=load_release(cls.release)
        cls.reference=make_reference(ROOT/"student_performance.csv",cls.release)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_divergence(self):
        self.assertAlmostEqual(divergence([100,100],[100,100])["psi"],0)
        out=divergence([200,0],[0,200])
        self.assertGreater(out["psi"],.25)
        self.assertTrue(0<out["js_divergence"]<=1)

    def test_batch_schema_and_invalid_rows(self):
        rows,q=parse_rows([SYNTHETIC_PROFILE,{**SYNTHETIC_PROFILE,"Absences":-1}],False)
        self.assertEqual((q["valid"],q["invalid"]),(1,1))
        report=monitor(self.reference,self.manifest,self.bundle,rows,q)
        self.assertEqual(report["status"],"critical")
        self.assertIsNone(report["performance"])
        self.assertEqual(report["drift"],{})
        path=self.dir/"bad.csv";path.write_text("StudentID,GPA\n1,3\n",encoding="utf-8")
        rows,q=read_batch(path);self.assertTrue(q["schema_error"])
        self.assertEqual(monitor(self.reference,self.manifest,self.bundle,rows,q)["status"],"critical")

    def test_approved_csv(self):
        path=self.dir/"valid.csv"
        with path.open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=FEATURES)
            writer.writeheader();writer.writerow(SYNTHETIC_PROFILE)
        rows,q=read_batch(path)
        self.assertEqual(q["valid"],1)
        self.assertFalse(q["labeled"])

    def test_reference_version_integrity(self):
        with self.assertRaises(ValueError):
            monitor({**self.reference,"release_id":"wrong"},self.manifest,self.bundle,[],
                    {"received":0,"valid":0,"invalid":0,"labeled":False,"schema_error":False})

    def test_synthetic_scenarios(self):
        report=demo(ROOT/"student_performance.csv",self.release,self.dir/"demo")
        scenarios=report["scenarios"]
        self.assertEqual(scenarios["historical_replay"]["status"],"ok")
        shift=scenarios["synthetic_feature_shift"]
        self.assertEqual(shift["status"],"critical")
        self.assertIsNone(shift["performance"])
        self.assertTrue(any(a["code"]=="feature_drift" for a in shift["alerts"]))
        outcome=scenarios["synthetic_outcome_shift"]
        self.assertTrue(any(a["code"]=="mae_degradation" for a in outcome["alerts"]))
        self.assertTrue(all(v["psi"]==0 for v in outcome["drift"].values()))
        self.assertTrue(any(a["code"]=="invalid_rows" for a in scenarios["synthetic_invalid_rows"]["alerts"]))
        self.assertNotIn("StudentID",json.dumps(report))
