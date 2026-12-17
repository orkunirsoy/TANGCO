import unittest

from reproduction.figures.figure_1 import deployment, evaluate, rows, select


class FigureOne(unittest.TestCase):
    def test_table(self):
        values, audit = evaluate()
        self.assertEqual(len(values), 10)
        self.assertEqual(len(audit), 190)
        self.assertIn(("uniform", "oregon_as", "instance", 2, "uniform", True,
                       0.23734765744615702), audit)
        self.assertAlmostEqual(values["uniform", "oregon_as"]["global"], .34231397985)
        self.assertAlmostEqual(values["pareto", "oregon_as"]["rule"], .36457187636)
        self.assertAlmostEqual(values["uniform", "us_power"]["instance"], .03643380804)

    def test_reporting_cannot_change_winner(self):
        group = [r for r in rows("scores") if r["network"] == "oregon_as" and r["load"] == "uniform"]
        _, before = select(group)
        for r in group:
            r["report_auc"] = str(1 - float(r["report_auc"]))
        _, after = select(group)
        self.assertEqual([x[:-1] for x in before], [x[:-1] for x in after])
        with self.assertRaises(ValueError):
            select(group + [group[0]])

    def test_uniform_timing(self):
        values, _ = evaluate()
        points = {m: (t, a) for l, m, t, a in deployment(values) if l == "uniform"}
        self.assertEqual(set(points), {"global", "instance", "rule", "tlr", "heur"})
        self.assertAlmostEqual(points["global"][0], 2.021045326)
        self.assertAlmostEqual(points["global"][1], .1893161473)
        self.assertAlmostEqual(points["instance"][0], 804.94006517)

    def test_scaling(self):
        data = rows("scaling")
        self.assertEqual(len({r["graph"] for r in data}), 20)
        self.assertEqual(sum(r["family"] == "real" for r in data), 5)
        self.assertTrue(all(float(r["median_seconds"]) > 0 for r in data))
