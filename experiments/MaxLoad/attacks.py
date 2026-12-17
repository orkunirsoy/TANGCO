"""Max-load initial failures.

At failure fraction p the attacked set is the floor(p N) nodes with the
highest initial load. The sets are nested in p and do not depend on the
allocation. Ties are broken by a permutation from a fixed seed, so the
same loads always produce the same masks.
"""

from __future__ import annotations

import numpy as np

TIE_SEED = 0


def maxload_order(L0, tie_seed: int = TIE_SEED) -> np.ndarray:
    """Node indices, highest initial load first."""
    loads = np.asarray(L0, dtype=np.float64)
    tie = np.random.default_rng(int(tie_seed)).random(loads.shape[0])
    return np.lexsort((-tie, -loads))


def maxload_mask(L0, p: float, tie_seed: int = TIE_SEED) -> np.ndarray:
    """Boolean mask of the floor(p N) highest-load nodes."""
    loads = np.asarray(L0, dtype=np.float64)
    n = int(loads.shape[0])
    k = int(np.floor(float(p) * n))
    attacked = np.zeros(n, dtype=np.bool_)
    if k <= 0:
        return attacked
    if k >= n:
        attacked[:] = True
        return attacked
    attacked[maxload_order(loads, tie_seed)[:k]] = True
    return attacked


def precompute_maxload_attacks(L0, p_grid, tie_seed: int = TIE_SEED) -> dict:
    """One mask per p, shaped (1, N), matching the precompute_attacks dict."""
    loads = np.asarray(L0, dtype=np.float64)
    return {
        float(p): maxload_mask(loads, float(p), tie_seed)[None, :]
        for p in p_grid
    }
