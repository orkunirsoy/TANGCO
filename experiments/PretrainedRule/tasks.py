"""Task sampler shared with Global TANGCOpre.

One task is a training graph, a load draw, and a budget. The anchor's
informative band and the failure sets are built for that task. A draw is
rejected when the anchor has already collapsed, and the sampler tries again.
Validation tasks are frozen: every validation graph, each load distribution,
once per budget third.

The load draws, seeds, collapse screen, and band are the same calls as
``experiments/rq2_transferability/online_train.py``. Node features for the GNN are
not built, because this run scores a closed-form rule.
"""

from __future__ import annotations

import numpy as np

from tangco.engine.attacks import precompute_attacks
from tangco.engine.baselines import baseline_allocations
from tangco.engine.evaluation import auto_p_grid_train, estimate_auc, estimate_p_star

LOAD_PARAM_RANGES = {"uniform": (0.4, 0.8), "pareto": (2.0, 3.0)}
BUDGET_RATIO_RANGE = (0.5, 1.0)
BUDGET_THIRDS = ("low", "mid", "high")
LOAD_MEAN = 250.0

COLLAPSE_AUC_MAX = 0.015
COLLAPSE_P_STAR_MAX = 0.01
COLLAPSE_SCREEN_P = np.linspace(0.0, 0.5, 51)
COLLAPSE_SCREEN_K = 10


def sample_loads(N, dist, param, mean, seed):
    """Node loads with the given mean. Matches Global TANGCOpre at half-width 0.6 and shape 2."""
    rng = np.random.default_rng(seed)
    if dist == "uniform":
        half = mean * param
        return rng.uniform(mean - half, mean + half, size=N)
    if dist == "pareto":
        return (rng.pareto(a=param, size=N) + 1) * (mean * (param - 1) / param)
    raise ValueError(f"Unknown load distribution {dist!r}")


def prepare_graph(g):
    return dict(graph_id=str(g["graph_id"]), neighbors=g["neighbors"], N=len(g["neighbors"]))


def _build_task(graph, *, load_dist, load_param, budget_ratio, load_seed, attack_seed,
                K_attacks, anchor, load_mean):
    """One (graph, load, budget) task, or None if the anchor collapses on it."""
    neighbors = graph["neighbors"]
    L0 = sample_loads(graph["N"], load_dist, load_param, load_mean, load_seed)
    budget_B = float(budget_ratio) * float(L0.sum())
    S_base = baseline_allocations(neighbors, L0, budget_B)[anchor]

    screen_auc, screen_curve = estimate_auc(
        neighbors, L0, S_base, COLLAPSE_SCREEN_P, K=COLLAPSE_SCREEN_K, seed=0
    )
    p_star = estimate_p_star(screen_curve)
    if screen_auc <= COLLAPSE_AUC_MAX and p_star is not None and p_star <= COLLAPSE_P_STAR_MAX:
        return None

    p_grid = auto_p_grid_train(neighbors, L0, S_base, K=20, seed=0)
    return dict(
        graph=graph,
        graph_id=graph["graph_id"],
        load_dist=load_dist,
        load_param=float(load_param),
        budget_ratio=float(budget_ratio),
        L0=L0,
        budget_B=budget_B,
        S_base=S_base,
        p_grid=p_grid,
        attacks=precompute_attacks(graph["N"], p_grid, K_attacks, seed=attack_seed),
    )


def draw_training_task(graphs, graph_index, rng, *, load_dists, load_param_ranges,
                       budget_ratio_range, max_draws, **build):
    """Fresh load and budget for the scheduled graph, redrawn while the anchor collapses.

    After ``max_draws`` collapsed draws on one graph, moves to a random other graph.
    Returns the task and the number of rejected draws.
    """
    rejected = 0
    while True:
        load_dist = load_dists[rng.integers(len(load_dists))]
        load_param = float(rng.uniform(*load_param_ranges[load_dist]))
        budget_ratio = float(rng.uniform(*budget_ratio_range))
        load_seed, attack_seed = (int(s) for s in rng.integers(0, 2**31 - 1, size=2))
        task = _build_task(
            graphs[graph_index], load_dist=load_dist, load_param=load_param,
            budget_ratio=budget_ratio, load_seed=load_seed, attack_seed=attack_seed, **build,
        )
        if task is not None:
            return task, rejected
        rejected += 1
        if rejected % max_draws == 0:
            graph_index = int(rng.integers(len(graphs)))


def build_validation_tasks(val_graphs, *, load_dists, load_param_ranges, budget_ratio_range,
                           val_seed, max_tasks=None, **build):
    """Frozen validation tasks drawn from the training ranges.

    ``max_tasks`` stops after that many kept tasks. The full run leaves it unset.
    """
    rng = np.random.default_rng([int(val_seed), 2])
    edges = np.linspace(*budget_ratio_range, len(BUDGET_THIRDS) + 1)
    tasks, skipped = [], []
    for graph in val_graphs:
        for load_dist in load_dists:
            for third, lo, hi in zip(BUDGET_THIRDS, edges[:-1], edges[1:]):
                load_param = float(rng.uniform(*load_param_ranges[load_dist]))
                budget_ratio = float(rng.uniform(lo, hi))
                load_seed, attack_seed = (int(s) for s in rng.integers(0, 2**31 - 1, size=2))
                task = _build_task(
                    graph, load_dist=load_dist, load_param=load_param, budget_ratio=budget_ratio,
                    load_seed=load_seed, attack_seed=attack_seed, **build,
                )
                if task is None:
                    skipped.append((graph["graph_id"], load_dist, load_param, budget_ratio))
                else:
                    task["budget_third"] = third
                    tasks.append(task)
                    if max_tasks is not None and len(tasks) >= max_tasks:
                        return tasks, skipped
    if not tasks:
        raise ValueError("Every validation task collapsed at the anchor")
    return tasks, skipped


def permutation_schedule(n_graphs, n_steps, seed):
    """Graph order: random permutations of all graphs, back to back."""
    rng = np.random.default_rng(seed)
    schedule = []
    while len(schedule) < n_steps:
        schedule.extend(rng.permutation(n_graphs).tolist())
    return schedule[:n_steps]
