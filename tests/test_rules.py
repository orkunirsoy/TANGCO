import unittest
import numpy as np
from reproduction import rules
from reproduction.figures.figure_1 import evaluate
from tangco.rules import pla, tlr


class Rules(unittest.TestCase):
    def test_matched_targets(self):
        intervals = []
        breakdown = {}
        data, selected = rules.compare(intervals, breakdown)
        self.assertEqual((len(data), len(selected)), (110, 450))
        fig, _ = evaluate()
        shared = [r for r in data if r["pla"] != "" and r["tlr"] != ""]
        self.assertEqual(len(shared), 20)
        self.assertEqual(len(breakdown), 20)
        self.assertEqual(len(intervals), 390)
        for row in shared:
            values = breakdown[row["load"], row["network"]]
            self.assertEqual(len(values), 11)
            self.assertEqual(values["tlr", "fixed"], row["tlr"])
            if row["realization"]:
                continue
            ref = fig[row["load"], row["network"]]
            for m in ("heur", "global", "tlr", "instance", "pla"):
                self.assertAlmostEqual(row[m], ref["rule" if m == "pla" else m], places=12)
        for row in rules.comparisons(data, intervals):
            self.assertEqual(row["n"], row["wins"] + row["inconclusive"] + row["losses"] + row["unavailable"])
            if row["rule"] == "tlr" and row["reference"] == "heur":
                self.assertEqual(row["unavailable"], row["n"])
            if (row["rule"], row["target"], row["reference"]) == ("pla", "real", "instance"):
                self.assertEqual((row["wins"], row["inconclusive"], row["losses"]), (15, 17, 13))
                self.assertEqual((row["mean_wins"], row["mean_ties"], row["mean_losses"]), (18, 3, 24))
        for row in data:
            if row["realization"] == "01":
                self.assertEqual(row["tlr"] != "", row["load"] in rules.PAIR and row["budget"] == .75)
            if row["realization"] in ("09","10"):
                self.assertEqual(row["pla"], "")

    def test_allocation(self):
        risk, degree, load = [1, 3], [2, 1], [1, 2]
        for x in rules.read("rules/pla"):
            params = {k:float(x[k]) for k in ("alpha","beta","gamma","a","b","c")}
            allocation = pla(risk, degree, load, 9, **params)
            self.assertAlmostEqual(allocation.sum(), 9)
            self.assertTrue(np.all(allocation >= 0))
        for x in rules.read("rules/tlr"):
            exponent = float(x["exponent"])
            np.testing.assert_allclose(tlr(risk, 9, exponent),
                pla(risk, degree, load, 9, alpha=1, beta=0, gamma=0, a=exponent, b=1, c=1))

    def test_explanatory_fits(self):
        data = rules.fits()
        self.assertEqual(len(data), 20)
        self.assertEqual(sum(r["fits"] for r in data), 548)
        for row in data:
            values = [row[k] for k in ("risk","degree","load_added","core")]
            self.assertTrue(0 <= min(values) <= max(values) <= 1)
            self.assertTrue(np.all(np.diff(values) >= -1e-10))
