import unittest
from scipy.stats import ttest_ind
from reproduction import transfer
from tangco.evaluation.intervals import interval


class Intervals(unittest.TestCase):
    def test_fixed_reference(self):
        ci = interval([.1,.2,.3,.4,.5], .25)
        self.assertAlmostEqual(ci["upper"], .05 + 2.7764451052 * .005**.5)
        self.assertEqual(ci["outcome"], "inconclusive")
        self.assertEqual(interval([.4]*3, .4)["outcome"], "inconclusive")
        self.assertEqual(interval(.2, [.4,.5,.6,.4,.5])["outcome"], "loss")
        self.assertEqual(interval(.5,.4)["outcome"], "unavailable")
        with self.assertRaises(ValueError):
            interval([.4], .1)

    def test_welch(self):
        left, right = [.4,.5,.45], [.1,.2,.15,.17,.14]
        ref = ttest_ind(left, right, equal_var=False).confidence_interval()
        ci = interval(left, right)
        self.assertEqual(ci["outcome"], "win")
        self.assertAlmostEqual(ci["lower"], ref.low)
        self.assertAlmostEqual(ci["upper"], ref.high)

    def test_transfer_shared_seeds(self):
        _, choices = transfer.evaluate("family")
        pairs = list(transfer.family_intervals(choices))
        self.assertEqual(len(pairs), 50)
        for load, wins in (("uniform",15), ("pareto",12)):
            cross = [r for r in pairs if r["load"] == load and r["network"] != r["source"]]
            self.assertEqual(sum(r["outcome"] == "win" for r in cross), wins)
