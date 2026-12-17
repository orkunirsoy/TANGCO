import unittest
import numpy as np
from reproduction import rules
from reproduction.figures.figure_1 import evaluate
from tangco.rules import pla, tlr


class Rules(unittest.TestCase):
    def test_matched_targets(self):
        data, selected = rules.compare()
        self.assertEqual((len(data), len(selected)), (110, 450))
        fig, _ = evaluate()
        shared = [r for r in data if r["pla"] != "" and r["tlr"] != ""]
        self.assertEqual(len(shared), 10)
        for row in shared:
            ref = fig[row["load"], row["network"]]
            for m in ("heur", "global", "tlr", "instance", "pla"):
                self.assertAlmostEqual(row[m], ref["rule" if m == "pla" else m], places=12)
        for row in rules.comparisons(data):
            self.assertEqual(row["n"], row["wins"] + row["ties"] + row["losses"])
        for row in data:
            if row["realization"] == "01":
                self.assertEqual(row["tlr"], "")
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
