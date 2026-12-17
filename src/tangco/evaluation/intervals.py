"""Pointwise training-seed intervals conditional on fixed failure sets."""
from math import isfinite, sqrt
from statistics import mean, variance

from scipy.stats import t


def interval(left, right):
    """Compare two seed samples, or pass a scalar for a fixed score."""
    means, components = [], []
    for sample in (left, right):
        if isinstance(sample, (int, float)):
            means.append(sample)
        else:
            values = list(sample)
            if len(values) < 2:
                raise ValueError("A training sample needs at least two seeds")
            means.append(mean(values))
            components.append((variance(values) / len(values), len(values) - 1))
    if not all(map(isfinite, means)):
        raise ValueError("Nonfinite AUC")
    delta = means[0] - means[1]
    if not components:
        return dict(delta=delta, lower="", upper="", outcome="unavailable")
    se2 = sum(v for v, _ in components)
    radius = 0.0
    if se2:
        # Welch-Satterthwaite reduces to n-1 with one stochastic method.
        df = se2**2 / sum(v*v / df for v, df in components)
        radius = float(t.ppf(.975, df)) * sqrt(se2)
    lo, hi = delta - radius, delta + radius
    outcome = "win" if lo > 0 else "loss" if hi < 0 else "inconclusive"
    return dict(delta=delta, lower=lo, upper=hi, outcome=outcome)


def counts(rows):
    outcomes = [r["outcome"] for r in rows]
    return dict(wins=outcomes.count("win"), inconclusive=outcomes.count("inconclusive"),
                losses=outcomes.count("loss"), unavailable=outcomes.count("unavailable"),
                mean_wins=sum(r["delta"] > 1e-12 for r in rows),
                mean_ties=sum(abs(r["delta"]) <= 1e-12 for r in rows),
                mean_losses=sum(r["delta"] < -1e-12 for r in rows))
