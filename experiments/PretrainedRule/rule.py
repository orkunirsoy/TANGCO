"""Additive power rule, the six-parameter formula used for the pretrained local rule.

q_v = α r_v^a / Σ r^a + β d_v^b / Σ d^b + γ ℓ_v^c / Σ ℓ^c,
and the budget is spent in proportion to q. Weights stay on the simplex.
Exponents stay in (0, exponent_hi]. This is the additive-power case of
experiments/rq5_rule_discovery/formulas.py, copied here so the run does not depend
on that folder being present on the host.
"""

from __future__ import annotations

import numpy as np

from tangco.engine.baselines import local_risk

FORMULA = "additive_power"
_WEIGHT_FLOOR = 0.02
_EXPONENT_FLOOR = 0.05
_WEIGHT_KEYS = ("alpha", "beta", "gamma")
_EXPONENT_KEYS = ("a", "b", "c")


def node_features(neighbors, L0):
    """Risk, degree, and load. All three are positive on a connected graph with positive loads."""
    degree = np.array([len(nbrs) for nbrs in neighbors], dtype=np.float64)
    risk = local_risk(neighbors, np.asarray(L0, dtype=np.float64))
    load = np.asarray(L0, dtype=np.float64)
    if np.any(risk <= 0) or np.any(degree <= 0) or np.any(load <= 0):
        raise ValueError("risk, degree, and load must be positive on every node")
    return risk, degree, load


def initial_params(band: str) -> dict[str, float]:
    """LR-FSA band starts at LR-FSA. Uniform band starts at equal weights on risk, degree, and load."""
    exponents = {"a": 1.0, "b": 1.0, "c": 1.0}
    if band == "lrfsa":
        return {"alpha": 1.0, "beta": 0.0, "gamma": 0.0, **exponents}
    if band == "uniform":
        return {"alpha": 1.0 / 3.0, "beta": 1.0 / 3.0, "gamma": 1.0 / 3.0, **exponents}
    raise ValueError(f"unknown band {band!r}")


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def _logit(unit: float) -> float:
    unit = float(np.clip(unit, 1e-6, 1.0 - 1e-6))
    return float(np.log(unit / (1.0 - unit)))


def _softmax(z: np.ndarray) -> np.ndarray:
    shift = np.asarray(z, dtype=np.float64)
    shift = shift - np.max(shift)
    weights = np.exp(shift)
    return weights / weights.sum()


def encode(params: dict[str, float], exponent_hi: float = 3.0) -> np.ndarray:
    """Unconstrained CMA start near `params`. A zero weight is moved just inside the simplex."""
    weights = np.array([params[key] for key in _WEIGHT_KEYS], dtype=np.float64)
    weights = np.maximum(weights, _WEIGHT_FLOOR)
    weights = weights / weights.sum()
    logits = np.log(weights)
    pieces = [logits - logits.mean()]
    for key in _EXPONENT_KEYS:
        exponent = min(max(float(params[key]), _EXPONENT_FLOOR), exponent_hi - 1e-6)
        pieces.append([_logit(exponent / exponent_hi)])
    return np.concatenate(pieces).astype(np.float64)


def decode(z: np.ndarray, exponent_hi: float = 3.0) -> dict[str, float]:
    """Map an unconstrained CMA vector to simplex weights and exponents in (0, exponent_hi)."""
    z = np.asarray(z, dtype=np.float64)
    weights = _softmax(z[: len(_WEIGHT_KEYS)])
    exponents = exponent_hi * _sigmoid(z[len(_WEIGHT_KEYS) :])
    params = {key: float(weight) for key, weight in zip(_WEIGHT_KEYS, weights)}
    params.update({key: float(exponent) for key, exponent in zip(_EXPONENT_KEYS, exponents)})
    return params


def _powered_share(values: np.ndarray, exponent: float) -> np.ndarray:
    if exponent == 0.0:
        return np.full(len(values), 1.0 / len(values))
    powered = np.power(values, exponent)
    return powered / powered.sum()


def allocation(risk, degree, load, params: dict[str, float], budget: float) -> np.ndarray:
    q = (
        params["alpha"] * _powered_share(risk, params["a"])
        + params["beta"] * _powered_share(degree, params["b"])
        + params["gamma"] * _powered_share(load, params["c"])
    )
    q = np.maximum(q, 0.0)
    total = float(q.sum())
    if total <= 0.0 or not np.isfinite(total):
        return np.full(len(q), budget / len(q))
    return budget * q / total
