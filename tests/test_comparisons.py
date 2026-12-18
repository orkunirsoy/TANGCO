import unittest
from statistics import median

from reproduction import comparisons
from reproduction.figures.deadlines import aggregate
from reproduction.figures.figure_1 import evaluate, NETWORKS, rows


class Comparisons(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cells, cls.decisions = comparisons.evaluate()

    def test_coverage(self):
        for method, size in [("instance", 495), ("pretrained_pla", 45),
                             ("nognn", 20), ("cmaes", 20), ("fixed_grid", 10), ("one_round", 10)]:
            for mode in ("selected", "uniform", "lrfsa"):
                subset = [r for r in self.cells if (r["method"], r["mode"], r["reference"]) ==
                          (method, mode, "heur")]
                self.assertEqual(len(subset), size)
                self.assertTrue(all(r["lower"] <= r["delta"] <= r["upper"] for r in subset))

    def test_overlap(self):
        values, _ = evaluate()
        for r in self.cells:
            key = r["load"], r["network"]
            if key not in values or r["budget"] != "0.75" or r["mode"] != "selected":
                continue
            if r["method"] in ("instance", "nognn"):
                self.assertAlmostEqual(r["auc"], values[key][r["method"]])
            ref = {"global_model": "global", "pla": "rule"}.get(r["reference"], r["reference"])
            self.assertAlmostEqual(r["reference_auc"], values[key][ref])

    def test_validation_tie(self):
        from tangco.evaluation import fallback
        for method in ("one_round", "fixed_grid", "cmaes"):
            self.assertTrue(fallback(dict(method=method, validation_auc=.2, anchor_validation_auc=.2)))


class Deadlines(unittest.TestCase):
    def test_common_deadline(self):
        data = rows("trajectories")
        table = list(aggregate(data, NETWORKS))
        last = {r[0]: r for r in table}
        self.assertAlmostEqual(last["global"][2], .18931614)
        self.assertAlmostEqual(last["rule"][2], .20605857)
        self.assertAlmostEqual(last["instance"][2], .18298093)
        self.assertEqual({r[0] for r in table if r[5]}, {"tlr"})
        with self.assertRaises(ValueError):
            list(aggregate(data + data[:1], NETWORKS))
        for n in ("oregon_as", "rocketfuel_as1221"):
            times = [float(r["seconds"]) for r in rows("tlr_repeats") if r["network"] == n]
            self.assertEqual(len(times), 3)
            self.assertEqual(median(times), max(float(r["seconds"]) for r in data
                                               if r["network"] == n and r["method"] == "tlr"))
