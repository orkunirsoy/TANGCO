"""Apply fitted local rules. Risk is the sum of neighboring load/degree."""
import numpy as np


def powered_share(values, exponent):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or np.any(x <= 0):
        raise ValueError("Expected a positive, finite vector")
    if not np.isfinite(exponent) or exponent < 0:
        raise ValueError("Invalid exponent")
    power = (x / x.max()) ** exponent
    return power / power.sum()


def tlr(risk, budget, exponent):
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Invalid budget")
    return budget * powered_share(risk, exponent)


def pla(risk, degree, load, budget, *, alpha, beta, gamma, a, b, c):
    """Mix normalized powers of risk, degree and load, in that order."""
    weights = np.asarray([alpha, beta, gamma], dtype=float)
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1):
        raise ValueError("Weights must be nonnegative and sum to one")
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Invalid budget")
    shares = np.stack([powered_share(risk, a), powered_share(degree, b),
                       powered_share(load, c)])
    return budget * (weights @ shares) / weights.sum()
