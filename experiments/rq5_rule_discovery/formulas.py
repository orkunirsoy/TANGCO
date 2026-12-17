"""Four local allocation rules fit by CMA-ES.

Each rule builds a nonnegative node score q_v from local risk r_v, degree d_v,
and load ell_v, then spends the budget in proportion to q_v. Risk, degree, and
load enter as shares of their own total. On these graphs all three are positive,
so the powers need no floor.
"""

from __future__ import annotations

import numpy as np

from tangco.engine.baselines import local_risk

FORMULAS = (
    "multiplicative",
    "additive",
    "additive_power",
    "additive_interaction",
)

# A coordinate that starts on the boundary of the simplex or the exponent box
# is placed just inside for the CMA mean, so the covariance can move it. The
# search still keeps the exact start as the incumbent until validation improves.
_WEIGHT_FLOOR = 0.02
_EXPONENT_FLOOR = 0.05


def node_features(neighbors, L0):
    """Return risk, degree, and load, each positive on a connected graph."""
    degree = np.array([len(nbrs) for nbrs in neighbors], dtype=np.float64)
    risk = local_risk(neighbors, np.asarray(L0, dtype=np.float64))
    load = np.asarray(L0, dtype=np.float64)
    if np.any(risk <= 0) or np.any(degree <= 0) or np.any(load <= 0):
        raise ValueError("risk, degree, and load must be positive on every node")
    return risk, degree, load


def initial_params(formula: str, band: str) -> dict[str, float]:
    """Exact start. The LR-FSA band starts at LR-FSA; the uniform band at Uniform when the formula can represent it."""
    if band not in {"uniform", "lrfsa"}:
        raise ValueError(f"unknown band {band!r}")
    if formula == "multiplicative":
        if band == "lrfsa":
            return {"a": 1.0, "b": 0.0, "c": 0.0}
        return {"a": 0.0, "b": 0.0, "c": 0.0}
    if formula == "additive":
        return {"alpha": 1.0 / 3.0, "beta": 1.0 / 3.0, "gamma": 1.0 / 3.0}
    if formula == "additive_power":
        exponents = {"a": 1.0, "b": 1.0, "c": 1.0}
        if band == "lrfsa":
            return {"alpha": 1.0, "beta": 0.0, "gamma": 0.0, **exponents}
        return {"alpha": 1.0 / 3.0, "beta": 1.0 / 3.0, "gamma": 1.0 / 3.0, **exponents}
    if formula == "additive_interaction":
        exponents = {"a": 1.0, "b": 1.0, "c": 1.0, "p": 1.0, "q": 1.0}
        if band == "lrfsa":
            return {"alpha": 1.0, "beta": 0.0, "gamma": 0.0, "eta": 0.0, **exponents}
        return {
            "alpha": 1.0 / 3.0,
            "beta": 1.0 / 3.0,
            "gamma": 1.0 / 3.0,
            "eta": 0.0,
            **exponents,
        }
    raise ValueError(f"unknown formula {formula!r}")


def _weight_keys(formula: str) -> tuple[str, ...]:
    if formula == "additive":
        return ("alpha", "beta", "gamma")
    if formula == "additive_power":
        return ("alpha", "beta", "gamma")
    if formula == "additive_interaction":
        return ("alpha", "beta", "gamma", "eta")
    return ()


def _exponent_keys(formula: str) -> tuple[str, ...]:
    if formula == "multiplicative":
        return ("a", "b", "c")
    if formula == "additive_power":
        return ("a", "b", "c")
    if formula == "additive_interaction":
        return ("a", "b", "c", "p", "q")
    return ()


def n_params(formula: str) -> int:
    return len(_weight_keys(formula)) + len(_exponent_keys(formula))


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


def encode(formula: str, params: dict[str, float], exponent_hi: float = 3.0) -> np.ndarray:
    """Unconstrained CMA start near `params`. Zeros are moved just inside the box."""
    pieces = []
    weight_keys = _weight_keys(formula)
    if weight_keys:
        weights = np.array([params[key] for key in weight_keys], dtype=np.float64)
        weights = np.maximum(weights, _WEIGHT_FLOOR)
        weights = weights / weights.sum()
        logits = np.log(weights)
        pieces.append(logits - logits.mean())
    for key in _exponent_keys(formula):
        exponent = min(max(float(params[key]), _EXPONENT_FLOOR), exponent_hi - 1e-6)
        pieces.append([_logit(exponent / exponent_hi)])
    return np.concatenate(pieces).astype(np.float64)


def decode(formula: str, z: np.ndarray, exponent_hi: float = 3.0) -> dict[str, float]:
    """Map an unconstrained CMA vector to simplex weights and exponents in [0, exponent_hi]."""
    z = np.asarray(z, dtype=np.float64)
    params: dict[str, float] = {}
    cursor = 0
    weight_keys = _weight_keys(formula)
    if weight_keys:
        weights = _softmax(z[cursor : cursor + len(weight_keys)])
        cursor += len(weight_keys)
        for key, weight in zip(weight_keys, weights):
            params[key] = float(weight)
    exponents = exponent_hi * _sigmoid(z[cursor:])
    for key, exponent in zip(_exponent_keys(formula), exponents):
        params[key] = float(exponent)
    return params


def _share(values: np.ndarray) -> np.ndarray:
    return values / values.sum()


def _powered_share(values: np.ndarray, exponent: float) -> np.ndarray:
    if exponent == 0.0:
        return np.full(len(values), 1.0 / len(values))
    powered = np.power(values, exponent)
    return powered / powered.sum()


def _log_share_score(share: np.ndarray, exponent: float) -> np.ndarray:
    """share**exponent, stabilized by subtracting the max log score."""
    if exponent == 0.0:
        return np.ones(len(share), dtype=np.float64)
    log_score = exponent * np.log(share)
    log_score -= np.max(log_score)
    return np.exp(log_score)


def score(risk, degree, load, formula: str, params: dict[str, float]) -> np.ndarray:
    risk_share = _share(risk)
    degree_share = _share(degree)
    load_share = _share(load)

    if formula == "multiplicative":
        q = _log_share_score(risk_share, params["a"])
        q *= _log_share_score(degree_share, params["b"])
        q *= _log_share_score(load_share, params["c"])
        return q

    if formula == "additive":
        return (
            params["alpha"] * risk_share
            + params["beta"] * degree_share
            + params["gamma"] * load_share
        )

    risk_term = _powered_share(risk, params["a"])
    degree_term = _powered_share(degree, params["b"])
    load_term = _powered_share(load, params["c"])
    q = (
        params["alpha"] * risk_term
        + params["beta"] * degree_term
        + params["gamma"] * load_term
    )
    if formula == "additive_power":
        return q
    if formula == "additive_interaction":
        interaction = _log_share_score(risk_share, params["p"])
        interaction *= _log_share_score(degree_share, params["q"])
        interaction /= interaction.sum()
        return q + params["eta"] * interaction
    raise ValueError(f"unknown formula {formula!r}")


def allocation(risk, degree, load, formula: str, params: dict[str, float], budget: float) -> np.ndarray:
    q = np.maximum(score(risk, degree, load, formula, params), 0.0)
    total = float(q.sum())
    if total <= 0.0 or not np.isfinite(total):
        return np.full(len(q), budget / len(q))
    return budget * q / total
