"""Full-covariance CMA-ES over a local allocation rule.

The reward budget matches one job of the separable CMA-ES ablation: 6,400
evaluations of the mean survival on that anchor's informative band, with 32
failure sets per band point. Validation uses a fixed set of 30 failure sets
and the returned coefficients are the ones with the best validation AUC.

The ablation searches one weight per node, so it uses a diagonal covariance.
Here the vector has 3, 6, or 9 entries, and the covariance is full.
"""

from __future__ import annotations

import math
import time

import numpy as np

from tangco.engine.attacks import precompute_attacks
from tangco.engine.evaluation import estimate_auc

from formulas import allocation, decode, encode, initial_params, n_params, node_features


def _first_within(history: list[dict], final: float, tol: float) -> dict:
    """First validation checkpoint whose best-so-far is within tol of the final best."""
    for row in history:
        if row["best_val_auc"] >= final - tol:
            return {key: row[key] for key in ("fevals", "seconds", "n_cascade")}
    last = history[-1]
    return {key: last[key] for key in ("fevals", "seconds", "n_cascade")}


def population_size(dimension: int) -> int:
    """Default CMA-ES population, 4 + floor(3 ln d)."""
    return 4 + int(math.floor(3.0 * math.log(dimension)))


def search(
    neighbors,
    L0,
    budget: float,
    formula: str,
    band: str,
    p_grid_train: np.ndarray,
    *,
    train_seed: int = 0,
    max_fevals: int = 6400,
    sigma0: float = 0.2,
    k_train: int = 32,
    k_val: int = 30,
    val_seed: int = 456,
    exponent_hi: float = 3.0,
    refresh_generations: int = 50,
    verbose: bool = True,
) -> dict:
    import cma

    t_start = time.perf_counter()

    features = node_features(neighbors, L0)
    n_nodes = len(L0)
    # The ablation refreshes and validates on the clock of the N-dimensional
    # population. Use that same count of reward evaluations per graph.
    lambda_n = population_size(n_nodes)
    dimension = n_params(formula)
    popsize = population_size(dimension)

    init = initial_params(formula, band)
    x0 = encode(formula, init, exponent_hi)

    def allocate_from(params: dict) -> np.ndarray:
        return allocation(*features, formula, params, budget)

    current_train_seed = int(train_seed)
    attacks_train = precompute_attacks(n_nodes, p_grid_train, k_train, seed=current_train_seed)
    attacks_val = precompute_attacks(n_nodes, p_grid_train, k_val, seed=int(val_seed))

    def auc_on(S, attacks) -> float:
        return float(estimate_auc(neighbors, L0, S, p_grid_train, attacks_by_p=attacks)[0])

    best_S = allocate_from(init)
    best_params = dict(init)
    best_val = auc_on(best_S, attacks_val)
    n_val_evals = 1
    n_band = len(p_grid_train)

    def cascades(fevals: int) -> int:
        """Cascade simulations spent so far: reward scores plus validation scores."""
        return fevals * n_band * int(k_train) + n_val_evals * n_band * int(k_val)

    def checkpoint(fevals: int) -> dict:
        return {"fevals": fevals, "seconds": time.perf_counter() - t_start, "n_cascade": cascades(fevals)}

    # Where the returned allocation was found, so cost can be reported to the
    # selected solution instead of to the end of the search.
    best_at = checkpoint(0)
    global trajectory
    trajectory = [(best_at["seconds"], float(best_val), best_S.copy())]
    history = [{"fevals": 0, "val_auc": best_val, "best_val_auc": best_val, "sigma": float(sigma0),
                "seconds": best_at["seconds"], "n_cascade": best_at["n_cascade"]}]
    if verbose:
        print(f"  start val_auc={best_val:.4f}  dim={dimension}  popsize={popsize}")

    # The cascade AUC is piecewise constant, so a flat generation is ordinary.
    # The default flat-fitness stops would end the search well short of the
    # 6,400 evaluations used in the ablation. Stop at that cap instead.
    es = cma.CMAEvolutionStrategy(
        x0,
        float(sigma0),
        {
            "seed": int(train_seed),
            "maxfevals": int(max_fevals),
            "popsize": popsize,
            "verbose": -9,
            "tolflatfitness": 1e12,
            "tolfun": 0,
            "tolfunhist": 0,
            "tolx": 0,
            "minstd": 1e-4,
        },
    )

    next_val = lambda_n
    next_refresh = refresh_generations * lambda_n

    while not es.stop():
        xs = es.ask()
        rewards = []
        for x in xs:
            S = allocate_from(decode(formula, x, exponent_hi))
            reward = auc_on(S, attacks_train)
            rewards.append(reward)
        es.tell(xs, [-reward for reward in rewards])

        fevals = int(es.result.evaluations)
        if fevals >= next_refresh:
            current_train_seed += 1
            attacks_train = precompute_attacks(
                n_nodes, p_grid_train, k_train, seed=current_train_seed
            )
            if verbose:
                print(f"  refreshed training failures at fevals={fevals}")
            while fevals >= next_refresh:
                next_refresh += refresh_generations * lambda_n

        if fevals >= next_val:
            params = decode(formula, np.asarray(es.mean, dtype=np.float64), exponent_hi)
            S = allocate_from(params)
            val_auc = auc_on(S, attacks_val)
            n_val_evals += 1
            now = checkpoint(fevals)
            if val_auc > best_val:
                best_val = val_auc
                best_at = now
                trajectory.append((now["seconds"],float(best_val),S.copy()))
                best_S = S
                best_params = params
            history.append(
                {
                    "fevals": fevals,
                    "val_auc": val_auc,
                    "best_val_auc": best_val,
                    "seconds": now["seconds"],
                    "n_cascade": now["n_cascade"],
                    "sigma": float(es.sigma),
                }
            )
            if verbose:
                print(f"  fevals={fevals}  val={val_auc:.4f}  best={best_val:.4f}")
            while fevals >= next_val:
                next_val += lambda_n

    return {
        "best_S": best_S,
        "best_params": best_params,
        "init_params": init,
        "val_auc": float(best_val),
        "n_reward_evals": int(es.result.evaluations),
        "stop": sorted(es.stop().keys()),
        "n_val_evals": n_val_evals,
        "popsize": popsize,
        "lambda_n": lambda_n,
        "history": history,
        "best_at": best_at,
        "within_at": {f"{tol:g}": _first_within(history, best_val, tol) for tol in (0.005, 0.001)},
    }
