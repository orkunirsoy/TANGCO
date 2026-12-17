import unittest
from reproduction import transfer as t
from reproduction.figures.figure_1 import evaluate


class Transfer(unittest.TestCase):
    def test_global(self):
        rows, choices = t.evaluate("global")
        self.assertEqual(len(rows), 135)
        self.assertEqual(len(choices), 135 * (1 + 3 + 5))
        totals = {r["target"]: (r["wins"], r["inconclusive"], r["losses"])
                  for r in t.summary(rows) if r["load"] == "All"}
        self.assertEqual(totals, {"Real": (24, 20, 1), "Synthetic": (84, 6, 0)})

    def test_figure_one_overlap(self):
        figure, _ = evaluate()
        data, _ = t.evaluate("global")
        overlap = {(r["load"], r["network"]): r for r in data
                   if r["budget"] == .75 and r["network"] in t.REAL and r["load"] in t.FAMILY_LOADS}
        self.assertEqual(figure.keys(), overlap.keys())
        for key, row in overlap.items():
            for method in ("heur", "global", "instance"):
                self.assertAlmostEqual(row[method], figure[key][method], places=12)

    def test_matrix(self):
        family, choices = t.evaluate("family")
        global_data, _ = t.evaluate("global")
        self.assertEqual(len(family), 100)
        picked = [r for r in choices if r["method"] == "family"]
        self.assertEqual(len(picked), 500)
        self.assertFalse(any(r["fallback"] for r in picked))
        rows = list(t.matrix(family, global_data))
        self.assertEqual(len(rows), 14)
        for row in rows:
            if row["source"] not in t.SYN:
                continue
            for target in t.SYN:
                scores = [r["delta"] for r in family if r["source"] == row["source"]
                          and r["network"] == target and r["load"] == row["load"]]
                self.assertEqual(len(scores), 2)
                self.assertAlmostEqual(row[target], sum(scores)/2)
