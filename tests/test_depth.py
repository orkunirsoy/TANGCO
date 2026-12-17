import unittest
from reproduction import depth


class Depth(unittest.TestCase):
    def test_grid_and_rebuttal(self):
        tables, audit = depth.compute()
        self.assertEqual(len(audit), 1200)
        self.assertEqual(len(tables), 40)
        for a in depth.ANCHORS:
            self.assertEqual(sum(r["anchor"] == a for r in tables), 20)
        rows = {r["network"]: r for r in tables
                if r["anchor"] == "uniform" and r["load"] == "pareto"}
        for n, values in {"er": (.263, .301, .312), "powerlaw_cm": (.178, .290, .299),
                          "oregon_as": (.243, .283, .331), "us_power": (.020, .022, .030)}.items():
            self.assertEqual(tuple(round(rows[n][k], 3) for k in ("anchor_auc", "K0", "K1")), values)
        self.assertEqual(round(rows["us_power"]["K5"], 3), .039)

    def test_no_reporting_floor(self):
        records = depth.read("depth")
        _, before = depth.compute(records)
        for r in records:
            r["report_auc"] = "0"
        _, after = depth.compute(records)
        self.assertEqual([x["fallback"] for x in before], [x["fallback"] for x in after])
        for row in after:
            if not row["fallback"]:
                self.assertEqual(row["auc"], 0)

    def test_missing_or_duplicate_seed(self):
        records = depth.read("depth")
        for broken in (records[:-1], records + records[:1]):
            with self.assertRaises(ValueError):
                depth.compute(broken)
