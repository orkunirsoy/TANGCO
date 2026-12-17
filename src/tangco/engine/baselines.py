import numpy as np

# A3 γ grid: applied only to risk, never to degree.
#   risk family:           S ∝ risk^γ
#   risk/degree family:    S ∝ risk^γ / degree  (plus γ-free S ∝ risk/degree)
A3_GAMMAS = (0.25, 0.5, 0.625, 0.75)

# Explicit suffixes so 0.5 → g050 (not g05).
_GAMMA_SUFFIX = {
    0.25: "g025",
    0.5: "g050",
    0.625: "g0625",
    0.75: "g075",
}

# Display-friendly method keys for A3 closed-form rules (9 rules).
A3_METHOD_KEYS = (
    "risk_g025",
    "risk_g050",
    "risk_g0625",
    "risk_g075",
    "risk_over_deg",  # S ∝ risk / degree (no γ)
    "risk_over_deg_g025",
    "risk_over_deg_g050",
    "risk_over_deg_g0625",
    "risk_over_deg_g075",
)

STOCK_METHOD_KEYS = ("uniform", "degree", "load", "lrfsa")


def _gamma_key_suffix(gamma: float) -> str:
    """Map 0.25→g025, 0.5→g050, 0.625→g0625, 0.75→g075."""
    key = float(gamma)
    if key in _GAMMA_SUFFIX:
        return _GAMMA_SUFFIX[key]
    text = f"{key:.4f}".rstrip("0").rstrip(".")
    if "." in text:
        whole, frac = text.split(".", 1)
        return f"g{int(whole):d}{frac}"
    return f"g{text}"


def local_risk(neighbors, L0) -> np.ndarray:
    """One-hop LR-FSA local risk: r_i = sum_{j~i} L_j / max(d_j, 1)."""
    N = len(neighbors)
    L0 = np.asarray(L0, dtype=np.float64)
    deg = np.array([len(neighbors[i]) for i in range(N)], dtype=np.float64)
    risk = np.zeros(N, dtype=np.float64)
    for i, nbrs in enumerate(neighbors):
        if not nbrs:
            continue
        nbrs_arr = np.asarray(nbrs, dtype=np.int64)
        risk[i] = np.sum(L0[nbrs_arr] / np.maximum(deg[nbrs_arr], 1.0))
    return risk


def _normalize_to_budget(weights: np.ndarray, B: float) -> np.ndarray:
    w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-12)
    return B * w / w.sum()


def baseline_allocations(neighbors, L0, B):
    """
    Compute all baseline allocations.

    Returns dict with keys:
        'uniform', 'degree', 'load', 'lrfsa'

    Any of these keys may be used as the GNN anchor (residual base).
    """
    N = len(neighbors)
    deg = np.array([len(neighbors[i]) for i in range(N)], dtype=np.float64)
    L0 = np.asarray(L0, dtype=np.float64)

    S_uniform = np.full(N, B / N, dtype=np.float64)
    S_degree = _normalize_to_budget(deg, B)
    S_load = _normalize_to_budget(L0, B)
    S_lrfsa = _normalize_to_budget(local_risk(neighbors, L0), B)

    return {
        "uniform": S_uniform,
        "degree": S_degree,
        "load": S_load,
        "lrfsa": S_lrfsa,
    }


def a3_allocations(neighbors, L0, B, gammas=A3_GAMMAS):
    """
    Closed-form A3 distilled rules.

    - ``risk_g*``:            S ∝ risk^γ
    - ``risk_over_deg``:      S ∝ risk / degree  (no γ)
    - ``risk_over_deg_g*``:   S ∝ risk^γ / degree   (γ on risk only — not degree)

    Note: do **not** use (risk/degree)^γ; that was an earlier incorrect form.
    """
    L0 = np.asarray(L0, dtype=np.float64)
    deg = np.maximum(
        np.array([len(neighbors[i]) for i in range(len(neighbors))], dtype=np.float64),
        1.0,
    )
    risk_safe = np.maximum(local_risk(neighbors, L0), 1e-12)

    out = {
        "risk_over_deg": _normalize_to_budget(risk_safe / deg, B),
    }
    for gamma in gammas:
        suffix = _gamma_key_suffix(float(gamma))
        risk_pow = np.power(risk_safe, float(gamma))
        out[f"risk_{suffix}"] = _normalize_to_budget(risk_pow, B)
        out[f"risk_over_deg_{suffix}"] = _normalize_to_budget(risk_pow / deg, B)
    return out


def all_a3_eval_allocations(neighbors, L0, B, gammas=A3_GAMMAS):
    """Stock baselines + nine A3 rules for a single evaluate_all_methods call."""
    out = baseline_allocations(neighbors, L0, B)
    out.update(a3_allocations(neighbors, L0, B, gammas=gammas))
    return out
