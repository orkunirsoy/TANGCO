import csv
import unittest

from reproduction.figures.figure_1 import DATA, endpoints, evaluate, rows


class Paper(unittest.TestCase):
    def test_timing_points(self):
        points = {
            m: (s, auc, lo, hi, full)
            for m, s, auc, lo, hi, full in endpoints(evaluate()[1])
        }
        expected = {
            "instance": (598.404, 0.182981),
            "rule": (195.370, 0.206059),
            "global": (2.049, 0.189316),
            "nognn": (475.165, 0.116643),
            "tlr": (4.437, 0.151665),
            "heur": (2.464, 0.123268),
        }
        self.assertEqual(set(points), set(expected))
        for m, (seconds, score) in expected.items():
            s, auc, lo, hi, full = points[m]
            self.assertAlmostEqual(s, seconds, places=3)
            self.assertAlmostEqual(auc, score, places=6)
            self.assertLessEqual(s, full)
            if m not in ("heur", "tlr"):
                self.assertTrue(lo < auc < hi)
        self.assertEqual(round(points["rule"][-1]), 865)
        self.assertEqual(round(points["instance"][-1]), 959)

    def test_pretraining(self):
        runs = rows("pretraining")
        self.assertEqual(len(runs), 6)
        self.assertTrue(all(int(r["iterations"]) == 10000 for r in runs))
        self.assertAlmostEqual(
            sum(float(r["seconds"]) for r in runs) / 3600, 110.67613, places=5
        )

    def test_survival(self):
        with (DATA.parent / "figure3.csv").open() as f:
            data = list(csv.DictReader(f))
        self.assertEqual(len(data), 31)
        for i, r in enumerate(data):
            self.assertAlmostEqual(float(r["p"]), i / 200)
            for m in ("Degree", "Load", "LR-FSA", "Equal", "TANGCO"):
                self.assertTrue(0 <= float(r[m]) <= 1)
