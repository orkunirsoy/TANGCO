"""Cascade kernels with a redistribution-mode switch.

Mode 0 is a line-for-line copy of ``tangco.engine.cascade`` equal-split.
Modes 1 and 2 keep the same synchronous update and global fallback, and
only change how a failed node's current load is shared among alive neighbors:

    0 equal     — 1 / n_alive_neighbors
    1 degree    — proportional to the neighbor's original degree
    2 residual  — proportional to spare capacity max(cap - load, 0)

Loads stay exogenous: they accumulate by redistribution and are never
recomputed from shortest paths.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from tangco.engine.csr import neighbors_to_csr

REDIST_EQUAL = 0
REDIST_DEGREE = 1
REDIST_RESIDUAL = 2

REDIST_NAME_TO_MODE = {
    "equal": REDIST_EQUAL,
    "degree": REDIST_DEGREE,
    "residual": REDIST_RESIDUAL,
}


def parse_redist_mode(value) -> int:
    if value is None:
        return REDIST_EQUAL
    if isinstance(value, (int, np.integer)):
        mode = int(value)
        if mode not in (REDIST_EQUAL, REDIST_DEGREE, REDIST_RESIDUAL):
            raise ValueError(f"Unknown redistribution mode {mode}")
        return mode
    key = str(value).strip().lower()
    if key not in REDIST_NAME_TO_MODE:
        raise ValueError(
            f"Unknown redistribution {value!r}; expected one of {sorted(REDIST_NAME_TO_MODE)}"
        )
    return REDIST_NAME_TO_MODE[key]


@njit(cache=True)
def _degrees_from_csr(indptr):
    n = indptr.shape[0] - 1
    deg = np.empty(n, dtype=np.float64)
    for i in range(n):
        deg[i] = float(indptr[i + 1] - indptr[i])
    return deg


@njit(cache=True)
def _neighbor_weight(v, alive, load, cap, deg, redist_mode):
    if not alive[v]:
        return 0.0
    if redist_mode == REDIST_DEGREE:
        return deg[v]
    leftover = cap[v] - load[v]
    if leftover < 0.0:
        return 0.0
    return leftover


@njit(cache=True)
def _release_weighted(u, released, indptr, indices, alive, load, cap, deg, delta, redist_mode):
    """Share ``released`` into ``delta``. Returns the leftover sent to the global dump."""
    start = indptr[u]
    end = indptr[u + 1]
    weight_sum = 0.0
    for k in range(start, end):
        weight_sum += _neighbor_weight(indices[k], alive, load, cap, deg, redist_mode)
    if weight_sum <= 0.0:
        return released
    inv = released / weight_sum
    for k in range(start, end):
        v = indices[k]
        w = _neighbor_weight(v, alive, load, cap, deg, redist_mode)
        if w > 0.0:
            delta[v] += w * inv
    return 0.0


@njit(cache=True)
def _simulate_cascade_csr(indptr, indices, L0, S, attacked, max_rounds=10_000, redist_mode=0):
    """
    Synchronous cascade on a CSR graph.
    Returns the fraction of surviving nodes.
    """
    N = L0.shape[0]
    cap = L0 + S

    alive = np.ones(N, dtype=np.bool_)
    load = L0.copy()
    fail = attacked.copy()

    alive_count = 0
    for i in range(N):
        if fail[i]:
            alive[i] = False
        else:
            alive_count += 1
    if alive_count == 0:
        return 0.0

    delta = np.zeros(N, dtype=np.float64)
    deg = _degrees_from_csr(indptr) if redist_mode == REDIST_DEGREE else np.zeros(N, dtype=np.float64)

    for _round in range(max_rounds):
        any_fail = False
        for i in range(N):
            if fail[i]:
                any_fail = True
                break
        if not any_fail:
            break

        for i in range(N):
            delta[i] = 0.0

        global_total = 0.0
        for u in range(N):
            if not fail[u]:
                continue
            released = load[u]
            if released <= 0.0:
                continue
            if redist_mode == REDIST_EQUAL:
                start = indptr[u]
                end = indptr[u + 1]
                surv_count = 0
                for k in range(start, end):
                    if alive[indices[k]]:
                        surv_count += 1
                if surv_count > 0:
                    share = released / surv_count
                    for k in range(start, end):
                        v = indices[k]
                        if alive[v]:
                            delta[v] += share
                else:
                    global_total += released
            else:
                global_total += _release_weighted(
                    u, released, indptr, indices, alive, load, cap, deg, delta, redist_mode
                )

        global_add = (global_total / alive_count) if alive_count > 0 else 0.0
        for i in range(N):
            if alive[i]:
                load[i] += delta[i] + global_add
        for u in range(N):
            if fail[u]:
                load[u] = 0.0

        new_fail = np.zeros(N, dtype=np.bool_)
        new_any = False
        for i in range(N):
            if alive[i] and load[i] > cap[i]:
                new_fail[i] = True
                new_any = True

        if not new_any:
            break

        for i in range(N):
            if new_fail[i]:
                alive[i] = False
                alive_count -= 1
        if alive_count <= 0:
            return 0.0

        fail = new_fail

    return alive_count / N


@njit(cache=True)
def _simulate_cascade_csr_with_stats(indptr, indices, L0, S, attacked, max_rounds=10_000, redist_mode=0):
    """
    Cascade with depth statistics.

    Returns
    -------
    survival_fraction     : fraction of surviving nodes
    rounds_to_stabilize   : cascade rounds until no new failures
    fraction_late_failures: fraction of all failures occurring after round 1
    """
    N = L0.shape[0]
    cap = L0 + S

    alive = np.ones(N, dtype=np.bool_)
    load = L0.copy()
    fail = attacked.copy()

    alive_count = 0
    initial_failures = 0
    for i in range(N):
        if fail[i]:
            alive[i] = False
            initial_failures += 1
        else:
            alive_count += 1
    if alive_count == 0:
        return 0.0, 0, 0.0

    total_failures = initial_failures
    late_failures = 0
    delta = np.zeros(N, dtype=np.float64)
    rounds = 0
    deg = _degrees_from_csr(indptr) if redist_mode == REDIST_DEGREE else np.zeros(N, dtype=np.float64)

    for _round in range(max_rounds):
        any_fail = False
        for i in range(N):
            if fail[i]:
                any_fail = True
                break
        if not any_fail:
            break

        rounds += 1

        for i in range(N):
            delta[i] = 0.0
        global_total = 0.0

        for u in range(N):
            if not fail[u]:
                continue
            released = load[u]
            if released <= 0.0:
                continue
            if redist_mode == REDIST_EQUAL:
                start = indptr[u]
                end = indptr[u + 1]
                surv_count = 0
                for k in range(start, end):
                    if alive[indices[k]]:
                        surv_count += 1
                if surv_count > 0:
                    share = released / surv_count
                    for k in range(start, end):
                        v = indices[k]
                        if alive[v]:
                            delta[v] += share
                else:
                    global_total += released
            else:
                global_total += _release_weighted(
                    u, released, indptr, indices, alive, load, cap, deg, delta, redist_mode
                )

        global_add = (global_total / alive_count) if alive_count > 0 else 0.0
        for i in range(N):
            if alive[i]:
                load[i] += delta[i] + global_add
        for u in range(N):
            if fail[u]:
                load[u] = 0.0

        new_fail = np.zeros(N, dtype=np.bool_)
        new_any = False
        for i in range(N):
            if alive[i] and load[i] > cap[i]:
                new_fail[i] = True
                new_any = True

        if not new_any:
            break

        round_failures = 0
        for i in range(N):
            if new_fail[i]:
                alive[i] = False
                alive_count -= 1
                round_failures += 1

        total_failures += round_failures
        if _round > 0:   # failures in round > 1 are "late"
            late_failures += round_failures

        if alive_count <= 0:
            frac_late = late_failures / total_failures if total_failures > 0 else 0.0
            return 0.0, rounds, frac_late

        fail = new_fail

    frac_late = late_failures / total_failures if total_failures > 0 else 0.0
    return alive_count / N, rounds, frac_late


@njit(cache=True, parallel=True)
def _mean_survival_parallel(indptr, indices, L0_arr, S_arr, attack_mat, redist_mode=0):
    """Parallel mean survival fraction over K attack masks (shape K x N)."""
    K = attack_mat.shape[0]
    vals = np.empty(K, dtype=np.float64)
    for k in prange(K):
        vals[k] = _simulate_cascade_csr(
            indptr, indices, L0_arr, S_arr, attack_mat[k], 10_000, redist_mode
        )
    return vals.mean()


def simulate_cascade(neighbors, L0, S, attacked, max_rounds=10_000, redist_mode=0):
    """Public wrapper: single-attack cascade, returns survival fraction."""
    indptr, indices = neighbors_to_csr(neighbors)
    return float(_simulate_cascade_csr(
        indptr, indices,
        np.asarray(L0, dtype=np.float64),
        np.asarray(S, dtype=np.float64),
        np.asarray(attacked, dtype=np.bool_),
        max_rounds,
        int(redist_mode),
    ))
