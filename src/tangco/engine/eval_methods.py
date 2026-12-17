from tqdm.auto import tqdm

from .attacks import precompute_attacks, precompute_nested_attacks
from .evaluation import estimate_auc, estimate_p_star, evaluate_with_cascade_stats

def evaluate_all_methods(
    neighbors, L0, budget_B, S_methods, p_grid_eval,
    K_eval=30, seed=999, record_cascade_stats=True, verbose=True,
    show_progress=False, progress_desc="Evaluating",
    nested_attacks: bool = False,
):
    """
    Evaluate each method in S_methods over a common set of attack masks.

    When record_cascade_stats=True (intended for final evaluation only),
    the cascade simulator also records per-attack depth statistics averaged
    over the same masks used for AUC.

    Returns
    -------
    results : dict  method_name -> {
        'auc': float,
        'p_star': float | None,
        'curve': dict p -> float,
        # only if record_cascade_stats:
        'mean_rounds': dict p -> float,
        'mean_late_frac': dict p -> float,
    }
    """
    N = len(neighbors)
    if show_progress:
        mode = "nested" if nested_attacks else "independent"
        tqdm.write(
            f"  Precomputing eval attacks ({mode}, K={K_eval}, |p|={len(p_grid_eval)}) ..."
        )
    precompute = precompute_nested_attacks if nested_attacks else precompute_attacks
    attacks_eval = precompute(N, p_grid_eval, K_eval, seed=seed)

    results = {}
    method_iter = S_methods.items()
    if show_progress:
        method_iter = tqdm(
            list(method_iter),
            desc=progress_desc,
            unit="method",
            dynamic_ncols=True,
            leave=False,
        )
    for name, S in method_iter:
        if record_cascade_stats:
            auc, curve, mean_rounds, mean_late = evaluate_with_cascade_stats(
                neighbors, L0, S, p_grid_eval, attacks_eval,
                show_progress=show_progress,
                progress_desc=f"{name} p",
            )
            entry = dict(auc=auc, curve=curve, mean_rounds=mean_rounds, mean_late_frac=mean_late)
        else:
            auc, curve = estimate_auc(neighbors, L0, S, p_grid_eval, attacks_by_p=attacks_eval)
            entry = dict(auc=auc, curve=curve)

        entry["p_star"] = estimate_p_star(curve)
        results[name] = entry

        if verbose or show_progress:
            p_star_str = f"{entry['p_star']:.3f}" if entry["p_star"] is not None else ">grid"
            tqdm.write(f"    {name:>22s}: AUC={auc:.4f}  p*={p_star_str}")

    return results
