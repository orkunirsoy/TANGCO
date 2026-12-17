import numpy as np
from numba import njit, prange

from .csr import neighbors_to_csr

@njit(cache=True)
def _simulate_cascade_csr(indptr, indices, L0, S, attacked, max_rounds=10_000):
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
def _simulate_cascade_csr_with_stats(indptr, indices, L0, S, attacked, max_rounds=10_000):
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
def _mean_survival_parallel(indptr, indices, L0_arr, S_arr, attack_mat):
    """Parallel mean survival fraction over K attack masks (shape K x N)."""
    K = attack_mat.shape[0]
    vals = np.empty(K, dtype=np.float64)
    for k in prange(K):
        vals[k] = _simulate_cascade_csr(indptr, indices, L0_arr, S_arr, attack_mat[k])
    return vals.mean()


def simulate_cascade(neighbors, L0, S, attacked, max_rounds=10_000):
    """Public wrapper: single-attack cascade, returns survival fraction."""
    indptr, indices = neighbors_to_csr(neighbors)
    return float(_simulate_cascade_csr(
        indptr, indices,
        np.asarray(L0, dtype=np.float64),
        np.asarray(S, dtype=np.float64),
        np.asarray(attacked, dtype=np.bool_),
        max_rounds=max_rounds,
    ))
