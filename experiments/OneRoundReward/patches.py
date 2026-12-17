"""Runtime swap: train TANGCO on first-round survival instead of the full cascade.

``tangco.engine/`` is not edited. ``apply_patches`` replaces the
``estimate_auc`` name inside ``tangco.engine.training`` only, so the
training reward and the validation score (checkpoint selection and the anchor
check) both use first-round survival. Two things keep the full cascade:

- the anchor's informative band (``auto_p_grid_train`` in
  ``tangco.engine.evaluation``), computed once from the anchor allocation;
- the final evaluation (``tangco.engine.eval_methods``), the paper's
  101-point AUC with the full multi-round cascade.

First-round survival: the attacked nodes fail, each failed node splits its load
equally among its active neighbors (global fallback when it has none, as in the
paper's kernel), loads are updated once, and every node whose load now exceeds
its capacity counts as failed. The returned value is the fraction of nodes
still alive after that one round.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

_APPLIED = False


@njit(cache=True)
def _one_round_survival_csr(indptr, indices, L0, S, attacked):
    N = L0.shape[0]
    cap = L0 + S
    alive = np.ones(N, dtype=np.bool_)
    alive_count = 0
    for i in range(N):
        if attacked[i]:
            alive[i] = False
        else:
            alive_count += 1
    if alive_count == 0:
        return 0.0
    delta = np.zeros(N, dtype=np.float64)
    global_total = 0.0
    for u in range(N):
        if not attacked[u]:
            continue
        released = L0[u]
        if released <= 0.0:
            continue
        start = indptr[u]
        end = indptr[u + 1]
        surv = 0
        for k in range(start, end):
            if alive[indices[k]]:
                surv += 1
        if surv > 0:
            share = released / surv
            for k in range(start, end):
                v = indices[k]
                if alive[v]:
                    delta[v] += share
        else:
            global_total += released
    global_add = global_total / alive_count
    survivors = 0
    for i in range(N):
        if alive[i] and L0[i] + delta[i] + global_add <= cap[i]:
            survivors += 1
    return survivors / N


@njit(cache=True, parallel=True)
def _mean_one_round_parallel(indptr, indices, L0_arr, S_arr, attack_mat):
    K = attack_mat.shape[0]
    vals = np.empty(K, dtype=np.float64)
    for k in prange(K):
        vals[k] = _one_round_survival_csr(indptr, indices, L0_arr, S_arr, attack_mat[k])
    return vals.mean()


def estimate_auc_one_round(neighbors, L0, S, p_grid, attacks_by_p=None, K=5, seed=0):
    """Same signature and return value as ``evaluation.estimate_auc``."""
    from tangco.engine.attacks import sample_attack_mask
    from tangco.engine.csr import neighbors_to_csr

    N = len(neighbors)
    indptr, indices = neighbors_to_csr(neighbors)
    L0_arr = np.asarray(L0, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)
    rng = np.random.default_rng(seed)
    curve, vals = {}, []
    for p in p_grid:
        if attacks_by_p is None:
            mats = np.stack([sample_attack_mask(N, float(p), rng) for _ in range(K)])
        else:
            mats = np.asarray(attacks_by_p[float(p)], dtype=np.bool_)
        sv = float(_mean_one_round_parallel(indptr, indices, L0_arr, S_arr, mats))
        curve[float(p)] = sv
        vals.append(sv)
    return float(np.mean(vals)), curve


def apply_patches() -> None:
    global _APPLIED
    if _APPLIED:
        return
    import tangco.engine.training as training

    training.estimate_auc = estimate_auc_one_round
    _APPLIED = True
