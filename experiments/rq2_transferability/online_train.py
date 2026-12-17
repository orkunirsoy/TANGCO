"""Global TANGCOpre: one FiLM-conditioned policy trained across loads and budgets.

Built from the published TANGCOpre trainer (``tangco.engine/training.py``).
The REINFORCE step, noise schedule, residual softmax around the anchor, and
best-by-validation checkpointing are unchanged. What changed:

  - Every iteration draws a fresh task: the next training graph from a fixed
    random schedule, a load distribution with a randomly drawn shape
    parameter, and a budget ratio from a continuous range. Features, context,
    anchor, p band, and training attacks are built for that task. Tasks where
    the anchor has already collapsed are redrawn.
  - The policy is the local FiLM policy; the 16-number context from
    ``context.py`` modulates every message-passing layer.
  - Validation is a frozen set of tasks drawn from the training ranges: every
    validation graph gets each load distribution once per budget third
    (low / mid / high). The best weights are those with the largest mean AUC
    gain over the anchor; gains are also logged per load and per budget third.

Noise controls (added 2026-11-28 for the camera-ready; every default keeps the
rebuttal recipe exactly):
  - tasks_per_step: draw this many tasks per Adam step and average their
    REINFORCE losses; batch_size is then the number of samples per task.
  - adv_norm: divide each task's advantage by its reward std, so tasks with
    large reward spread do not dominate the step.
  - lr_schedule="cosine": decay lr to lr_min over the run. grad_clip: clip the
    gradient norm (0 = off).
  - ema_decay: keep an exponential moving average of the weights; validation,
    best-weight selection and the returned policy use the averaged weights.
  - snapshot_every: also save the (averaged) weights every this many
    iterations under <checkpoint dir>/snapshots/, so checkpoints from partway
    through training can be scored later.
"""

import copy
import csv
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
for path in (PROJECT_ROOT, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from tangco.engine.allocation import allocation_from_logits, make_base_logits
from tangco.engine.attacks import precompute_attacks
from tangco.engine.baselines import baseline_allocations
from tangco.engine.evaluation import auto_p_grid_train, estimate_auc, estimate_p_star
from tangco.engine.graphs import compute_node_features
from tangco.engine.progress import format_duration

from context import CONTEXT_DIM, FEATURE_NAMES, compute_context, node_degrees
from policy import MessagePassingPolicy, build_graph_wiring


# Uniform: half-width as a fraction of the mean. Pareto: shape a.
LOAD_PARAM_RANGES = {"uniform": (0.4, 0.8), "pareto": (2.0, 3.0)}
BUDGET_RATIO_RANGE = (0.5, 1.0)
BUDGET_THIRDS = ("low", "mid", "high")
LOAD_MEAN = 250.0

# Same collapse rule as the conditioned experiments, on a cheaper screen.
COLLAPSE_AUC_MAX = 0.015
COLLAPSE_P_STAR_MAX = 0.01
COLLAPSE_SCREEN_P = np.linspace(0.0, 0.5, 51)
COLLAPSE_SCREEN_K = 10


def sample_loads(N, dist, param, mean, seed):
    """Node loads with the given mean. Matches tangco.engine at half-width 0.6 and a = 2."""
    rng = np.random.default_rng(seed)
    if dist == "uniform":
        half = mean * param
        return rng.uniform(mean - half, mean + half, size=N)
    if dist == "pareto":
        return (rng.pareto(a=param, size=N) + 1) * (mean * (param - 1) / param)
    raise ValueError(f"Unknown load distribution {dist!r}")


def write_train_metrics_csv(path, logs):
    """Write the per-iteration log to CSV. Missing values become empty cells."""
    if not logs:
        return
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    columns = list(logs[0])
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for row in logs:
            writer.writerow({key: ("" if row.get(key) is None else row[key]) for key in columns})


def allocate_from_policy(
    policy, x, src, dst, inv_deg, base_logits, budget_B,
    *, context=None, tau=1.0, sigma=0.0, device="cpu",
):
    """Allocation for one graph. sigma=0 gives the deterministic allocation."""
    with torch.no_grad():
        mu_delta = policy(x, context=context, src=src, dst=dst, inv_deg=inv_deg)
    S_np, _, _ = allocation_from_logits(
        mu_delta, base_logits, budget_B, tau=tau, sigma=sigma, device=str(device)
    )
    return S_np


# ---------------------------------------------------------------------------
# Tasks: one graph under one load draw and one budget
# ---------------------------------------------------------------------------

def _prepare_graph(g, dev):
    """Everything about a graph that does not depend on its loads."""
    src, dst, inv_deg = build_graph_wiring(g["neighbors"])
    return dict(
        graph_id=str(g["graph_id"]),
        neighbors=g["neighbors"],
        N=len(g["neighbors"]),
        degrees=node_degrees(g["neighbors"]),
        src=src.to(dev),
        dst=dst.to(dev),
        inv_deg=inv_deg.to(dev),
    )


def _build_task(graph, *, load_dist, load_param, budget_ratio, load_seed, attack_seed,
                K_attacks, anchor, load_mean, tau, extended_features, dev):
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
    x_np = compute_node_features(neighbors, L0, extended=extended_features)
    context = compute_context(L0, graph["degrees"], budget_B)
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
        x=torch.from_numpy(np.asarray(x_np, dtype=np.float32)).to(dev),
        context=torch.from_numpy(context).to(dev),
        base_logits=make_base_logits(S_base, budget_B, tau, dev),
        attacks=precompute_attacks(graph["N"], p_grid, K_attacks, seed=attack_seed),
    )


def _draw_training_task(graphs, graph_index, rng, *, load_dists, load_param_ranges,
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


def _build_validation_tasks(val_graphs, *, load_dists, load_param_ranges, budget_ratio_range,
                            val_seed, **build):
    """Frozen validation tasks drawn from the training ranges.

    Each graph gets every load distribution once per budget third, so loads
    are balanced and every part of the budget range is covered on every graph.
    Shape parameters and budgets within a third are drawn at random.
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
    if not tasks:
        raise ValueError("Every validation task collapsed at the anchor")
    return tasks, skipped


def _build_permutation_schedule(n_graphs, iters, seed):
    """Graph order for training: random permutations of all graphs, back to back."""
    rng = np.random.default_rng(seed)
    schedule = []
    while len(schedule) < iters:
        schedule.extend(rng.permutation(n_graphs).tolist())
    return schedule[:iters]


# ---------------------------------------------------------------------------
# Policy and reward helpers
# ---------------------------------------------------------------------------

def _policy_logits(policy, task):
    g = task["graph"]
    return policy(task["x"], context=task["context"], src=g["src"], dst=g["dst"], inv_deg=g["inv_deg"])


def _deterministic_allocation(policy, task, tau, dev):
    """The policy's allocation with no exploration noise (sigma = 0)."""
    g = task["graph"]
    return allocate_from_policy(
        policy, task["x"], g["src"], g["dst"], g["inv_deg"], task["base_logits"],
        task["budget_B"], context=task["context"], tau=tau, device=dev,
    )


def _auc(task, S):
    """Mean survival over the task's p band, on the task's attacks."""
    return estimate_auc(
        task["graph"]["neighbors"], task["L0"], S, task["p_grid"], attacks_by_p=task["attacks"]
    )[0]


def _noise_scale(it, iters, sigma_start, sigma_end):
    """Exploration noise, annealed linearly from sigma_start to sigma_end."""
    frac = (it - 1) / max(1, iters - 1)
    return sigma_start + frac * (sigma_end - sigma_start)


def _snapshot(policy):
    return {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}


# ---------------------------------------------------------------------------
# One REINFORCE step and one validation pass
# ---------------------------------------------------------------------------

def _reinforce_loss(policy, task, *, batch_size, sigma, tau, lambda_delta, dev, adv_norm=False):
    """REINFORCE loss from batch_size noisy allocations of one task."""
    mu_delta = _policy_logits(policy, task)
    rewards, logprobs = [], []
    for _ in range(batch_size):
        S, _, logprob = allocation_from_logits(
            mu_delta, task["base_logits"], task["budget_B"], tau=tau, sigma=sigma, device=str(dev)
        )
        rewards.append(_auc(task, S))
        logprobs.append(logprob)

    rewards_t = torch.tensor(rewards, device=dev, dtype=torch.float32)
    advantage = rewards_t - rewards_t.mean()
    if adv_norm:
        advantage = advantage / (rewards_t.std() + 1e-6)
    loss = -(advantage.detach() * torch.stack(logprobs)).mean()
    loss = loss + lambda_delta * mu_delta.pow(2).mean()
    return rewards, rewards_t, loss


def _reinforce_step(policy, opt, task, *, batch_size, sigma, tau, lambda_delta, dev):
    """Score batch_size noisy allocations of one task and take one Adam step (rebuttal recipe)."""
    rewards, rewards_t, loss = _reinforce_loss(
        policy, task, batch_size=batch_size, sigma=sigma, tau=tau, lambda_delta=lambda_delta, dev=dev
    )
    opt.zero_grad()
    loss.backward()
    opt.step()
    return rewards, rewards_t, loss


def _lr_at(it, iters, lr, lr_min, schedule):
    if schedule == "constant":
        return lr
    if schedule == "cosine":
        frac = (it - 1) / max(1, iters - 1)
        return lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * frac))
    raise ValueError(f"unknown lr_schedule {schedule!r}")


def _evaluate_validation(policy, val_tasks, val_groups, tau, dev):
    """Deterministic allocation on every validation task: overall and per-group means."""
    aucs, deltas, shifts, mu_stds, mu_ranges = [], [], [], [], []
    deltas_by_group = defaultdict(list)
    for task in val_tasks:
        with torch.no_grad():
            mu_centered = _policy_logits(policy, task)
            mu_centered = mu_centered - mu_centered.mean()
            mu_stds.append(float(mu_centered.std().item()))
            mu_ranges.append(float((mu_centered.max() - mu_centered.min()).item()))
        S = _deterministic_allocation(policy, task, tau, dev)
        auc = float(_auc(task, S))
        delta = auc - task["anchor_val_auc"]
        aucs.append(auc)
        deltas.append(delta)
        deltas_by_group[task["load_dist"]].append(delta)
        deltas_by_group[f"budget_{task['budget_third']}"].append(delta)
        # Fraction of the budget moved away from the anchor.
        shifts.append(float(np.sum(np.abs(S - task["S_base"])) / task["budget_B"]))

    return dict(
        val_auc=float(np.mean(aucs)),
        val_delta_mean=float(np.mean(deltas)),
        **{f"val_delta_{group}": float(np.mean(deltas_by_group[group])) if deltas_by_group[group] else None
           for group in val_groups},
        rel_shift=float(np.mean(shifts)),
        mu_std=float(np.mean(mu_stds)),
        mu_range=float(np.mean(mu_ranges)),
    )


def _report_progress(iter_bar, log, *, iter_seconds, eta, verbose):
    delta = log["val_delta_mean"]
    if iter_bar is not None:
        iter_bar.set_postfix(
            R=f"{log['reward_mean']:.3f}",
            val="—" if delta is None else f"Δ{delta:.4f}", best=f"Δ{log['val_delta_best']:.3f}",
            eta=format_duration(eta), refresh=False,
        )
    elif verbose and (log["iter"] <= 5 or log["iter"] % 10 == 0):
        print(
            f"  iter {log['iter']:5d} | {log['graph_id']} {log['load_dist']}({log['load_param']:.2f}) "
            f"B={log['budget_ratio']:.2f} | mean_R={log['reward_mean']:.4f} "
            f"| val={'NA' if delta is None else f'Δ={delta:.6f}'} "
            f"| best_Δ={log['val_delta_best']:.6f} | sigma={log['sigma']:.3f} "
            f"| {iter_seconds:.1f}s | eta={format_duration(eta)}"
        )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_global_tangcopre(
    train_graphs,
    val_graphs,
    anchor,
    *,
    load_dists=("uniform", "pareto"),
    load_param_ranges=LOAD_PARAM_RANGES,
    budget_ratio_range=BUDGET_RATIO_RANGE,
    load_mean=LOAD_MEAN,
    K_train=32,
    K_val=30,
    train_seed=0,
    val_seed=456,
    iters=20000,
    batch_size=32,
    hidden=64,
    mp_layers=3,
    context_hidden=32,
    lr=1e-3,
    tau=1.0,
    sigma_start=0.3,
    sigma_end=0.1,
    lambda_delta=1e-4,
    device="cuda",
    val_every=256,
    early_stop_patience=0,
    extended_features=True,
    max_draws=20,
    checkpoint_path=None,
    checkpoint_every=256,
    verbose=True,
    show_progress=False,
    progress_desc=None,
    tasks_per_step=1,
    adv_norm=False,
    lr_schedule="constant",
    lr_min=1e-4,
    grad_clip=0.0,
    ema_decay=0.0,
    snapshot_every=0,
):
    """Train one FiLM-conditioned policy over graphs, loads, and budgets.

    ``train_graphs`` and ``val_graphs`` are lists of dicts with ``graph_id``
    and ``neighbors``. ``anchor`` is ``"uniform"`` or ``"lrfsa"``.

    Returns the policy with the best validation weights loaded, the
    per-iteration log, and that best state dict.
    """
    if not train_graphs or not val_graphs:
        raise ValueError("train_graphs and val_graphs must be non-empty")
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    dev = torch.device(device)
    load_dists = tuple(load_dists)
    budget_ratio_range = tuple(float(r) for r in budget_ratio_range)
    build = dict(anchor=anchor, load_mean=float(load_mean), tau=tau,
                 extended_features=extended_features, dev=dev)

    # --- Graphs and the frozen validation tasks ------------------------------
    graphs = [_prepare_graph(g, dev) for g in train_graphs]
    if show_progress:
        tqdm.write(f"  Building validation tasks ({len(val_graphs)} graphs x "
                   f"{len(load_dists)} loads x {len(BUDGET_THIRDS)} budget thirds, K={K_val}) ...")
    val_tasks, val_skipped = _build_validation_tasks(
        [_prepare_graph(g, dev) for g in val_graphs], load_dists=load_dists,
        load_param_ranges=load_param_ranges, budget_ratio_range=budget_ratio_range,
        val_seed=val_seed, K_attacks=K_val, **build,
    )
    val_groups = list(load_dists) + [f"budget_{third}" for third in BUDGET_THIRDS]
    in_dim = int(val_tasks[0]["x"].shape[1])

    # --- Policy starts exactly at the anchor ------------------------------
    torch.manual_seed(int(train_seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(train_seed))
    policy = MessagePassingPolicy(
        in_dim=in_dim, hidden=hidden, layers=mp_layers,
        context_dim=CONTEXT_DIM, context_hidden=context_hidden,
    ).to(dev)
    policy.zero_output_head()
    model_config = dict(
        model_type="film_gnn", in_dim=in_dim, hidden=int(hidden), mp_layers=int(mp_layers),
        context_dim=CONTEXT_DIM, context_hidden=int(context_hidden),
        context_features=list(FEATURE_NAMES),
    )
    sampling_config = dict(
        anchor=anchor, load_dists=list(load_dists),
        load_param_ranges={d: list(load_param_ranges[d]) for d in load_dists},
        budget_ratio_range=list(budget_ratio_range), load_mean=float(load_mean),
        K_train=int(K_train), K_val=int(K_val), train_seed=int(train_seed), val_seed=int(val_seed),
    )

    if verbose:
        warm = val_tasks[0]
        S_warm = _deterministic_allocation(policy, warm, tau, dev)
        S_anchor = warm["S_base"] * (warm["budget_B"] / warm["S_base"].sum())
        rel_err = np.linalg.norm(S_warm - S_anchor) / (np.linalg.norm(S_warm) + 1e-12)
        print(f"      [warm start] rel_error(sigma=0 vs S_base on {warm['graph_id']}) = {rel_err:.3e}")

    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    ema_policy = copy.deepcopy(policy) if ema_decay else None
    eval_policy = ema_policy if ema_policy is not None else policy
    recipe = dict(tasks_per_step=int(tasks_per_step), adv_norm=bool(adv_norm), lr_schedule=lr_schedule,
                  lr_min=float(lr_min), grad_clip=float(grad_clip), ema_decay=float(ema_decay),
                  snapshot_every=int(snapshot_every))
    snapshot_dir = Path(checkpoint_path).parent / "snapshots" if (checkpoint_path and snapshot_every) else None

    # --- The anchor is the first checkpoint ------------------------------
    for task in val_tasks:
        task["anchor_val_auc"] = float(_auc(task, _deterministic_allocation(policy, task, tau, dev)))
    best_val_score = 0.0
    best_val_auc = float(np.mean([t["anchor_val_auc"] for t in val_tasks]))
    best_policy_state = _snapshot(eval_policy)
    if verbose:
        print(f"      [recipe] {recipe}")
        print(f"      [anchor checkpoint] {len(val_tasks)} validation tasks, mean anchor AUC "
              f"{best_val_auc:.4f}; {len(val_skipped)} skipped (anchor collapsed)")

    schedule = _build_permutation_schedule(len(graphs), iters * int(tasks_per_step), train_seed)
    task_rng = np.random.default_rng([int(train_seed), 1])
    logs = []

    def save_checkpoint(iteration):
        torch.save(
            dict(
                policy=policy.state_dict(),
                optimizer=opt.state_dict(),
                iter=iteration,
                best_val_auc=best_val_auc,
                best_val_score=best_val_score,
                best_policy_state=best_policy_state,
                logs=logs,
                schedule=schedule,
                model_config=model_config,
                sampling_config=sampling_config,
                recipe=recipe,
                ema_policy=ema_policy.state_dict() if ema_policy is not None else None,
                val_tasks=[(t["graph_id"], t["load_dist"], t["load_param"], t["budget_ratio"])
                           for t in val_tasks],
                val_skipped=val_skipped,
            ),
            checkpoint_path,
        )

    # --- Training loop -------------------------------------------------------
    best_train_seen = -1e9
    patience_count = 0
    t_start = time.perf_counter()
    iter_bar = None
    iterations = range(1, iters + 1)
    if show_progress and iters > 1:
        iter_bar = tqdm(iterations, desc=progress_desc or f"Global TANGCOpre ({anchor})",
                        unit="iter", dynamic_ncols=True, leave=True)
        iterations = iter_bar

    for it in iterations:
        t_iter = time.perf_counter()
        sigma = _noise_scale(it, iters, sigma_start, sigma_end)
        if tasks_per_step == 1 and not adv_norm and lr_schedule == "constant" and not grad_clip:
            # Rebuttal recipe, unchanged.
            task, rejected = _draw_training_task(
                graphs, schedule[it - 1], task_rng, load_dists=load_dists,
                load_param_ranges=load_param_ranges, budget_ratio_range=budget_ratio_range,
                max_draws=max_draws, K_attacks=K_train, **build,
            )
            rewards, rewards_t, loss = _reinforce_step(
                policy, opt, task, batch_size=batch_size, sigma=sigma, tau=tau,
                lambda_delta=lambda_delta, dev=dev,
            )
        else:
            for group in opt.param_groups:
                group["lr"] = _lr_at(it, iters, lr, lr_min, lr_schedule)
            losses, all_rewards, rejected = [], [], 0
            for j in range(tasks_per_step):
                # Same graph order as the rebuttal schedule, tasks_per_step graphs per step.
                graph_index = schedule[((it - 1) * tasks_per_step + j) % len(schedule)]
                task, rej = _draw_training_task(
                    graphs, graph_index, task_rng, load_dists=load_dists,
                    load_param_ranges=load_param_ranges, budget_ratio_range=budget_ratio_range,
                    max_draws=max_draws, K_attacks=K_train, **build,
                )
                rejected += rej
                r, _, l = _reinforce_loss(policy, task, batch_size=batch_size, sigma=sigma, tau=tau,
                                          lambda_delta=lambda_delta, dev=dev, adv_norm=adv_norm)
                losses.append(l)
                all_rewards.extend(r)
            loss = torch.stack(losses).mean()
            opt.zero_grad()
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip)
            opt.step()
            rewards = all_rewards
            rewards_t = torch.tensor(all_rewards, dtype=torch.float32)
        if ema_policy is not None:
            with torch.no_grad():
                for p_ema, p in zip(ema_policy.parameters(), policy.parameters()):
                    p_ema.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)
        best_train_seen = max([best_train_seen, *rewards])

        val = dict(val_auc=None, val_delta_mean=None,
                   **{f"val_delta_{group}": None for group in val_groups},
                   rel_shift=None, mu_std=None, mu_range=None)
        if it % val_every == 0 or it == 1:
            val = _evaluate_validation(eval_policy, val_tasks, val_groups, tau, dev)
            if val["val_delta_mean"] > best_val_score:
                best_val_score = val["val_delta_mean"]
                best_val_auc = val["val_auc"]
                best_policy_state = _snapshot(eval_policy)
                patience_count = 0
            else:
                patience_count += 1

        log = dict(
            iter=it,
            graph_id=task["graph_id"],
            load_dist=task["load_dist"],
            load_param=task["load_param"],
            budget_ratio=task["budget_ratio"],
            rejected=rejected,
            sigma=float(sigma),
            lr=float(opt.param_groups[0]["lr"]),
            reward_mean=float(rewards_t.mean().item()),
            reward_best_train=float(best_train_seen),
            val_auc_best=best_val_auc,
            val_delta_best=best_val_score,
            loss=float(loss.item()),
            patience=patience_count,
            **val,
        )
        logs.append(log)
        eta = max(0.0, (iters - it) * ((time.perf_counter() - t_start) / it))
        _report_progress(iter_bar, log, iter_seconds=time.perf_counter() - t_iter, eta=eta, verbose=verbose)

        if snapshot_dir is not None and it % snapshot_every == 0:
            snapshot_dir.mkdir(parents=True, exist_ok=True)
            torch.save(dict(iter=it, policy=_snapshot(eval_policy), model_config=model_config,
                            recipe=recipe, val=val if val["val_delta_mean"] is not None else None),
                       snapshot_dir / f"iter_{it:06d}.pt")

        if checkpoint_path and it % checkpoint_every == 0:
            save_checkpoint(it)
            if verbose:
                print(f"      Checkpoint saved to {checkpoint_path} (iter {it})")

        if early_stop_patience and patience_count >= early_stop_patience:
            if verbose:
                print(f"      Early stop at iter {it} (patience={patience_count}).")
            break

    # --- Finish with the best validation weights --------------------------
    policy.load_state_dict(best_policy_state)
    if ema_policy is not None:
        ema_policy.load_state_dict(best_policy_state)
    if checkpoint_path:
        save_checkpoint(logs[-1]["iter"] if logs else 0)
        if verbose:
            print(f"      Final checkpoint saved to {checkpoint_path}")

    return policy, logs, best_policy_state
