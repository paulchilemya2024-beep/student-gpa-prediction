import math
import unittest
from pathlib import Path

from gpa_predictor.data import load_dataset
from gpa_predictor.statistics import (analyze, anova, bins, bootstrap_groups, cohen_d,
    holm, pearson, permutation_groups, quantile, welch_t)
from gpa_predictor.research_report import bars, markdown

class StatisticsTests(unittest.TestCase):
    def test_pearson(self):
        self.assertAlmostEqual(pearson([1,2,3],[2,4,6]),1)
        self.assertAlmostEqual(pearson([1,2,3],[6,4,2]),-1)
        with self.assertRaises(ValueError):
            pearson([1,1],[1,2])

    def test_known_group_statistics(self):
        groups=[[2,3,4],[0,1,2]]
        self.assertAlmostEqual(welch_t(groups),math.sqrt(6))
        self.assertAlmostEqual(cohen_d(groups),2)
        f,eta=anova(groups)
        self.assertAlmostEqual(f,6)
        self.assertAlmostEqual(eta,0.6)

    def test_holm(self):
        for actual,expected in zip(holm([.04,.01,.03,.002]),[.06,.03,.06,.008]):
            self.assertAlmostEqual(actual,expected)

    def test_resampling(self):
        groups=[[1,2,3,4],[4,5,6,7]]
        p=permutation_groups(groups,welch_t,99,42,absolute=True)
        self.assertGreaterEqual(p,.01)
        self.assertLessEqual(p,1)
        self.assertEqual(p,permutation_groups(groups,welch_t,99,42,absolute=True))
        ci=bootstrap_groups(groups,lambda g:sum(g[0])/len(g[0])-sum(g[1])/len(g[1]),100,42)
        self.assertLessEqual(ci[0],ci[1])

    def test_bins(self):
        rows=[{"x":0,"GPA":1},{"x":5,"GPA":2},{"x":10,"GPA":3}]
        result=bins(rows,"x",[0,5,10])
        self.assertEqual([v["n"] for v in result],[1,2])
        self.assertEqual(quantile([0,10],.25),2.5)

    def test_real_dataset_small_run(self):
        rows,q=load_dataset(Path(__file__).resolve().parents[1]/"student_performance.csv")
        report=analyze(rows,q,19,20)
        self.assertEqual(sum(v["n"] for v in report["gpa_histogram"]),2392)
        self.assertEqual(sum(v["n"] for v in report["attendance_bins"]),2392)
        self.assertEqual(sum(v["n"] for v in report["study_bins"]),2392)
        self.assertLess(report["tests"][0]["effect"],-.9)
        self.assertTrue(all(0<t["p_raw"]<=t["p_holm"]<=1 for t in report["tests"]))
        self.assertIn("not causal",markdown(report))
        self.assertIn("<svg",bars("test","example",["a"],[2],4,"Mean GPA"))
