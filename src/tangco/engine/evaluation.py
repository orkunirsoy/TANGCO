import numpy as np

from .attacks import precompute_attacks, sample_attack_mask
from .cascade import _mean_survival_parallel, _simulate_cascade_csr_with_stats
from .csr import neighbors_to_csr

def estimate_auc(neighbors, L0, S, p_grid, attacks_by_p=None, K=5, seed=0):
    """
    Estimate AUC and the full survival curve.

    Parameters
    ----------
    attacks_by_p : optional pre-computed attack dict (p -> (K,N) bool array).
                   If None, new masks are sampled on the fly.

    Returns
    -------
    auc   : float
    curve : dict p -> mean survival fraction
    """
    N = len(neighbors)
    indptr, indices = neighbors_to_csr(neighbors)
    L0_arr = np.asarray(L0, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)
    rng = np.random.default_rng(seed)

    curve = {}
    vals = []
    for p in p_grid:
        if attacks_by_p is None:
            mats = np.stack([sample_attack_mask(N, float(p), rng) for _ in range(K)])
        else:
            mats = np.asarray(attacks_by_p[float(p)], dtype=np.bool_)
        sv = float(_mean_survival_parallel(indptr, indices, L0_arr, S_arr, mats))
        curve[float(p)] = sv
        vals.append(sv)

    return float(np.mean(vals)), curve


def estimate_p_star(curve: dict, threshold: float = 0.0):
    """Return the smallest p where mean survival reaches zero (full collapse), or None."""
    for p in sorted(curve):
        if curve[p] <= threshold:
            return p
    return None


def evaluate_with_cascade_stats(neighbors, L0, S, p_grid, attacks_by_p,
                                  show_progress=False, progress_desc=None):
    """
    Final evaluation: AUC + per-attack cascade depth statistics.

    Uses the SAME attack masks as for AUC so results are directly comparable.

    Returns
    -------
    auc            : float
    curve          : dict p -> mean survival
    mean_rounds    : dict p -> average rounds to stabilisation
    mean_late_frac : dict p -> average fraction of late failures (after round 1)
    """
    N = len(neighbors)
    indptr, indices = neighbors_to_csr(neighbors)
    L0_arr = np.asarray(L0, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)

    curve, mean_rounds, mean_late_frac = {}, {}, {}
    auc_vals = []

    p_iter = p_grid
    if show_progress:
        from tqdm.auto import tqdm as _tqdm
        p_iter = _tqdm(p_grid, desc=progress_desc or "p-grid", leave=False, dynamic_ncols=True)

    for p in p_iter:
        mats = np.asarray(attacks_by_p[float(p)], dtype=np.bool_)
        K = mats.shape[0]
        svs, rds, lfs = [], [], []
        for k in range(K):
            sv, rd, lf = _simulate_cascade_csr_with_stats(
                indptr, indices, L0_arr, S_arr, mats[k]
            )
            svs.append(sv); rds.append(rd); lfs.append(lf)
        sv_mean = float(np.mean(svs))
        curve[float(p)] = sv_mean
        auc_vals.append(sv_mean)
        mean_rounds[float(p)] = float(np.mean(rds))
        mean_late_frac[float(p)] = float(np.mean(lfs))

    return float(np.mean(auc_vals)), curve, mean_rounds, mean_late_frac



def auto_p_grid_train(neighbors, L0, S_base, p_coarse=None,
                      K=20, seed=0, n_points=41, tol=0.05,
                      n_steps_back=3, n_steps_forward=3):
    if p_coarse is None:
        p_coarse = np.linspace(0.0, 1.0, 41)

    _, curve = estimate_auc(neighbors, L0, S_base, p_coarse, K=K, seed=seed)

    ps = np.array(sorted(curve))
    svs = np.array([curve[p] for p in ps])

    detached = np.abs(svs - (1 - ps)) >= tol
    detached_idx = np.where(detached)[0]
    if detached_idx.size:
        first_detached = int(detached_idx[0])
        p_lo = float(ps[max(0, first_detached - n_steps_back)])
    else:
        p_lo = float(ps[0])

    collapsed_idx = np.where(svs <= 0)[0]
    if collapsed_idx.size:
        first_collapsed = int(collapsed_idx[0])
        p_hi = float(ps[min(len(ps) - 1, first_collapsed + n_steps_forward)])
    else:
        p_hi = float(ps[-1])

    if p_hi <= p_lo:
        p_lo, p_hi = float(ps[0]), float(ps[-1])

    return np.linspace(p_lo, p_hi, n_points)
