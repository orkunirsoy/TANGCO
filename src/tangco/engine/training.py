import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from .allocation import allocation_from_logits, make_base_logits
from .attacks import precompute_attacks
from .evaluation import estimate_auc
from .graphs import compute_node_features
from .policy import FreeParameterPolicy, MessagePassingPolicy, build_graph_wiring
from .progress import format_duration

TRAIN_METRICS_COLUMNS = (
    "iter",
    "realization_id",
    "pack_id",
    "sigma",
    "reward_mean",
    "reward_best_train",
    "val_auc",
    "val_auc_best",
    "val_delta_mean",
    "val_delta_best",
    "rel_shift",
    "mu_std",
    "mu_range",
    "loss",
    "patience",
)


def write_train_metrics_csv(path: str | Path, logs: list[dict]) -> None:
    """Write per-iteration REINFORCE diagnostics for plotting and debugging."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=TRAIN_METRICS_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in logs:
            writer.writerow(
                {
                    key: ("" if row.get(key) is None else row[key])
                    for key in TRAIN_METRICS_COLUMNS
                }
            )


def _train_reinforce_loop(
    neighbors,
    L0,
    budget_B,
    p_grid_train,
    S_base,
    policy: nn.Module,
    mu_delta_fn,
    *,
    K_train=10,
    train_seed=123,
    iters=300,
    batch_size=16,
    lr=1e-3,
    tau=1.0,
    sigma_start=0.3,
    sigma_end=0.1,
    lambda_delta=1e-4,
    device="cuda",
    K_val=30,
    val_seed=456,
    val_every=10,
    early_stop_patience=10,
    post_training_anchor=False,
    train_refresh_every=50,
    checkpoint_path=None,
    checkpoint_every=50,
    verbose=True,
    show_progress=False,
    progress_desc=None,
):
    """
    Shared REINFORCE loop for GNN and no-GNN policies.

    ``mu_delta_fn`` must return a length-N tensor of logit residuals (attached to
    the computation graph).  ``policy`` supplies parameters for Adam and
    checkpointing.
    """
    _fmt_dur = format_duration
    N = len(neighbors)

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    dev = torch.device(device)

    base_logits = make_base_logits(S_base, budget_B, tau, dev)

    with torch.no_grad():
        mu0 = mu_delta_fn()
    S0, _, _ = allocation_from_logits(mu0, base_logits, budget_B, tau=tau, sigma=0.0, device=str(dev))
    rel_err = np.linalg.norm(S0 - S_base * (budget_B / S_base.sum())) / (np.linalg.norm(S0) + 1e-12)
    if verbose:
        print(f"      [warm start] rel_error(sigma=0 allocation vs S_base) = {rel_err:.3e}")

    opt = torch.optim.Adam(policy.parameters(), lr=lr)

    if show_progress:
        tqdm.write(f"  Precomputing attacks (train K={K_train}, val K={K_val}) ...")
    attacks_val = precompute_attacks(N, p_grid_train, K_val, seed=val_seed)
    current_train_seed = train_seed
    attacks_train = precompute_attacks(N, p_grid_train, K_train, seed=current_train_seed)

    def _auc_train(S_np):
        return estimate_auc(neighbors, L0, S_np, p_grid_train, attacks_by_p=attacks_train)[0]

    def _auc_val(S_np):
        return estimate_auc(neighbors, L0, S_np, p_grid_train, attacks_by_p=attacks_val)[0]

    # Match the main grid. Use the anchor only after learned checkpoint selection.
    anchor_val_auc = float(_auc_val(S_base))
    best_val_auc = -float("inf") if post_training_anchor else anchor_val_auc
    best_S = S_base.copy()
    best_policy_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    if verbose:
        print(f"      [anchor checkpoint] val_auc={anchor_val_auc:.6f}")

    best_train_seen = -1e9
    patience_count = 0
    logs = []
    best_S_snapshots = [(0, S0.copy())]
    t_start = time.perf_counter()

    use_bar = show_progress and iters > 1
    iter_range = range(1, iters + 1)
    if use_bar:
        iter_range = tqdm(
            iter_range,
            desc=progress_desc or "REINFORCE",
            unit="iter",
            dynamic_ncols=True,
            leave=True,
        )

    for it in iter_range:
        t_iter = time.perf_counter()

        if it > 1 and train_refresh_every and (it - 1) % train_refresh_every == 0:
            current_train_seed += 1
            attacks_train = precompute_attacks(N, p_grid_train, K_train, seed=current_train_seed)
            if verbose or show_progress:
                tqdm.write(f"      Refreshed training attacks at iter {it} (seed={current_train_seed})")

        frac = (it - 1) / max(1, iters - 1)
        sigma = sigma_start + frac * (sigma_end - sigma_start)

        t_gnn = time.perf_counter()
        mu_delta = mu_delta_fn()
        gnn_t = time.perf_counter() - t_gnn
        rewards, logprobs = [], []
        sim_t = 0.0
        for _ in range(batch_size):
            S_np, _, lp = allocation_from_logits(
                mu_delta, base_logits, budget_B, tau=tau, sigma=sigma, device=str(dev)
            )
            t_sim = time.perf_counter()
            R = _auc_train(S_np)
            sim_t += time.perf_counter() - t_sim
            rewards.append(R)
            logprobs.append(lp)
            if R > best_train_seen:
                best_train_seen = float(R)

        rewards_t = torch.tensor(rewards, device=dev, dtype=torch.float32)
        adv = rewards_t - rewards_t.mean()
        loss = -(adv.detach() * torch.stack(logprobs)).mean()
        loss = loss + lambda_delta * mu_delta.pow(2).mean()

        t_bwd = time.perf_counter()
        opt.zero_grad()
        loss.backward()
        opt.step()
        gnn_t += time.perf_counter() - t_bwd

        val_auc = rel_shift = mu_std = mu_range = None
        if it % val_every == 0 or it == 1:
            with torch.no_grad():
                mu_eval = mu_delta_fn()
                mu_c = mu_eval - mu_eval.mean()
                mu_std = float(mu_c.std().item())
                mu_range = float((mu_c.max() - mu_c.min()).item())

            S_eval, _, _ = allocation_from_logits(
                mu_eval, base_logits, budget_B, tau=tau, sigma=0.0, device=str(dev)
            )
            val_auc = _auc_val(S_eval)
            rel_shift = float(np.sum(np.abs(S_eval - S_base)) / budget_B)

            if val_auc > best_val_auc:
                best_val_auc = float(val_auc)
                best_S = S_eval.copy()
                best_policy_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
                patience_count = 0
            else:
                patience_count += 1

        iter_t = time.perf_counter() - t_iter
        total_t = time.perf_counter() - t_start
        eta = max(0.0, (iters - it) * (total_t / it))

        logs.append(
            dict(
                iter=it,
                sigma=float(sigma),
                reward_mean=float(rewards_t.mean().item()),
                reward_best_train=float(best_train_seen),
                val_auc=val_auc,
                val_auc_best=float(best_val_auc),
                rel_shift=rel_shift,
                mu_std=mu_std,
                mu_range=mu_range,
                loss=float(loss.item()),
                patience=patience_count,
                iter_t=float(iter_t),
                sim_t=float(sim_t),
                gnn_t=float(gnn_t),
            )
        )

        if use_bar:
            v_disp = f"{val_auc:.4f}" if val_auc is not None else "—"
            iter_range.set_postfix(
                R=f"{logs[-1]['reward_mean']:.3f}",
                val=v_disp,
                best=f"{best_val_auc:.3f}",
                eta=_fmt_dur(eta),
                refresh=False,
            )
        elif verbose and (it <= 5 or it % 10 == 0):
            v_str = "NA" if val_auc is None else f"{val_auc:.6f}"
            s_str = "NA" if rel_shift is None else f"{rel_shift:.4e}"
            print(
                f"  iter {it:4d} | mean_R={logs[-1]['reward_mean']:.4f} "
                f"| best_R={best_train_seen:.4f} | val={v_str} "
                f"| best_val={best_val_auc:.6f} | shift={s_str} "
                f"| sigma={sigma:.3f} | loss={loss.item():.6f} "
                f"| {iter_t:.1f}s | {total_t/60:.1f}m | eta={_fmt_dur(eta)}"
            )

        if it % 50 == 0 and best_S is not None:
            best_S_snapshots.append((it, best_S.copy()))

        if checkpoint_path and it % checkpoint_every == 0:
            torch.save(
                dict(
                    policy=policy.state_dict(),
                    optimizer=opt.state_dict(),
                    iter=it,
                    best_val_auc=best_val_auc,
                    best_S=best_S,
                    best_policy_state=best_policy_state,
                    logs=logs,
                    best_S_snapshots=best_S_snapshots,
                ),
                checkpoint_path,
            )
            if verbose:
                print(f"      Checkpoint saved to {checkpoint_path} (iter {it})")

        if early_stop_patience and patience_count >= early_stop_patience:
            if verbose:
                print(f"      Early stop at iter {it} (patience={patience_count}).")
            break

    if best_policy_state is not None:
        policy.load_state_dict(best_policy_state)
    if best_S is None:
        with torch.no_grad():
            mu_eval = mu_delta_fn()
        best_S, _, _ = allocation_from_logits(
            mu_eval, base_logits, budget_B, tau=tau, sigma=0.0, device=str(dev)
        )

    if not best_S_snapshots or best_S_snapshots[-1][0] != logs[-1]["iter"]:
        best_S_snapshots.append((logs[-1]["iter"], best_S.copy()))

    if best_val_auc <= anchor_val_auc:
        best_S = S_base.copy()
    logs[-1]["anchor_val_auc"] = anchor_val_auc
    return best_S, logs, best_S_snapshots


def train_gnn_reinforce(
    neighbors, L0, budget_B, p_grid_train, S_base,
    *,
    K_train=10, train_seed=123, iters=300, batch_size=16,
    hidden=64, mp_layers=3, lr=1e-3,
    tau=1.0, sigma_start=0.3, sigma_end=0.1, lambda_delta=1e-4,
    device="cuda",
    K_val=30, val_seed=456, val_every=10, early_stop_patience=10,
    post_training_anchor=False,
    train_refresh_every=50,
    p_grid_refresh_every=50,
    extended_features=True,
    checkpoint_path=None, checkpoint_every=50,
    verbose=True, show_progress=False, progress_desc=None,
):
    """
    Train the GNN policy via REINFORCE with a residual softmax parameterisation.

    Returns
    -------
    best_S           : best allocation array found (length N)
    logs             : list of per-iteration log dicts
    best_S_snapshots : list of (iter, S) snapshots taken every 50 iters
    """
    x_np = compute_node_features(neighbors, L0, extended=extended_features)

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    dev = torch.device(device)
    x = torch.from_numpy(x_np).to(dev)

    policy = MessagePassingPolicy(neighbors, in_dim=x_np.shape[1], hidden=hidden, layers=mp_layers).to(dev)
    with torch.no_grad():
        policy.output_proj.weight.zero_()
        policy.output_proj.bias.zero_()

    return _train_reinforce_loop(
        neighbors,
        L0,
        budget_B,
        p_grid_train,
        S_base,
        policy,
        lambda: policy(x),
        K_train=K_train,
        train_seed=train_seed,
        iters=iters,
        batch_size=batch_size,
        lr=lr,
        tau=tau,
        sigma_start=sigma_start,
        sigma_end=sigma_end,
        lambda_delta=lambda_delta,
        device=str(dev),
        K_val=K_val,
        val_seed=val_seed,
        val_every=val_every,
        early_stop_patience=early_stop_patience,
        post_training_anchor=post_training_anchor,
        train_refresh_every=train_refresh_every,
        checkpoint_path=checkpoint_path,
        checkpoint_every=checkpoint_every,
        verbose=verbose,
        show_progress=show_progress,
        progress_desc=progress_desc,
    )


def train_nognn_reinforce(
    neighbors, L0, budget_B, p_grid_train, S_base,
    *,
    K_train=10, train_seed=123, iters=300, batch_size=16,
    lr=1e-3,
    tau=1.0, sigma_start=0.3, sigma_end=0.1, lambda_delta=1e-4,
    device="cuda",
    K_val=30, val_seed=456, val_every=10, early_stop_patience=10,
    train_refresh_every=50,
    checkpoint_path=None, checkpoint_every=50,
    verbose=True, show_progress=False, progress_desc=None,
):
    """
    No-GNN ablation: free per-node logit deltas with the same REINFORCE loop.

    Uses the same residual-softmax allocation head and anchor warm-start as
    ``train_gnn_reinforce``; only the map to ``mu_delta`` differs.
    """
    N = len(neighbors)

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    dev = torch.device(device)

    policy = FreeParameterPolicy(N).to(dev)

    return _train_reinforce_loop(
        neighbors,
        L0,
        budget_B,
        p_grid_train,
        S_base,
        policy,
        policy,
        K_train=K_train,
        train_seed=train_seed,
        iters=iters,
        batch_size=batch_size,
        lr=lr,
        tau=tau,
        sigma_start=sigma_start,
        sigma_end=sigma_end,
        lambda_delta=lambda_delta,
        device=str(dev),
        K_val=K_val,
        val_seed=val_seed,
        val_every=val_every,
        early_stop_patience=early_stop_patience,
        train_refresh_every=train_refresh_every,
        checkpoint_path=checkpoint_path,
        checkpoint_every=checkpoint_every,
        verbose=verbose,
        show_progress=show_progress,
        progress_desc=progress_desc,
    )


def train_sep_cmaes(
    neighbors,
    L0,
    budget_B,
    p_grid_train,
    S_base,
    *,
    K_train=10,
    train_seed=123,
    iters=300,
    batch_size=16,
    lr=1e-3,
    tau=1.0,
    sigma0=0.2,
    device="cpu",
    K_val=30,
    val_seed=456,
    val_every=1,
    train_refresh_every=50,
    checkpoint_path=None,
    checkpoint_every=50,
    early_stop_patience=10,
    sigma_start=0.3,
    sigma_end=0.1,
    lambda_delta=1e-4,
    verbose=True,
    show_progress=False,
    progress_desc=None,
):
    """
    Separable (diagonal) CMA-ES on free residual logits.

    Same residual-softmax head and ``estimate_auc`` reward as no-GNN REINFORCE.
    FE budget is ``iters * batch_size`` so a default CAS cell matches the
    REINFORCE evaluation count (200 x 32 = 6400). Unused REINFORCE kwargs are
    accepted for a shared ``gnn_sweep`` call site.
    """
    del lr, early_stop_patience, sigma_start, sigma_end, lambda_delta  # unused

    import cma

    _fmt_dur = format_duration
    N = len(neighbors)
    max_fevals = int(iters) * int(batch_size)
    # Torch only for allocation_from_logits; CMA itself is NumPy/CPU.
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    # Allocation math is tiny; keep on CPU to avoid GPU sync overhead.
    dev = torch.device("cpu")
    base_logits = make_base_logits(S_base, budget_B, tau, dev)

    def _alloc(mu_np: np.ndarray) -> np.ndarray:
        mu = torch.from_numpy(np.asarray(mu_np, dtype=np.float32))
        S_np, _, _ = allocation_from_logits(
            mu, base_logits, budget_B, tau=tau, sigma=0.0, device=str(dev)
        )
        return S_np

    if show_progress:
        tqdm.write(f"  Precomputing attacks (train K={K_train}, val K={K_val}) ...")
    attacks_val = precompute_attacks(N, p_grid_train, K_val, seed=val_seed)
    current_train_seed = int(train_seed)
    attacks_train = precompute_attacks(N, p_grid_train, K_train, seed=current_train_seed)

    def _auc_train(S_np):
        return estimate_auc(neighbors, L0, S_np, p_grid_train, attacks_by_p=attacks_train)[0]

    def _auc_val(S_np):
        return estimate_auc(neighbors, L0, S_np, p_grid_train, attacks_by_p=attacks_val)[0]

    S0 = _alloc(np.zeros(N, dtype=np.float32))
    if verbose:
        rel_err = np.linalg.norm(S0 - S_base * (budget_B / (S_base.sum() + 1e-12))) / (
            np.linalg.norm(S0) + 1e-12
        )
        print(f"      [warm start] rel_error(sigma=0 allocation vs S_base) = {rel_err:.3e}")

    anchor_val_auc = float(_auc_val(S_base))
    best_val_auc = anchor_val_auc
    best_S = S_base.copy()
    best_mu = np.zeros(N, dtype=np.float64)
    best_train_seen = float(_auc_train(S0))
    if verbose:
        print(f"      [anchor checkpoint] val_auc={anchor_val_auc:.6f}")

    es = cma.CMAEvolutionStrategy(
        np.zeros(N, dtype=np.float64),
        float(sigma0),
        {
            "CMA_diagonal": True,
            "seed": int(train_seed),
            "maxfevals": max_fevals,
            "verbose": -9,
        },
    )

    logs: list[dict] = []
    best_S_snapshots = [(0, S0.copy())]
    t_start = time.perf_counter()
    gen = 0

    use_bar = show_progress and max_fevals > 1
    pbar = None
    if use_bar:
        pbar = tqdm(
            total=max_fevals,
            desc=progress_desc or "sep-CMA-ES",
            unit="fe",
            dynamic_ncols=True,
            leave=True,
        )

    while not es.stop():
        gen += 1
        t_iter = time.perf_counter()

        if gen > 1 and train_refresh_every and (gen - 1) % train_refresh_every == 0:
            current_train_seed += 1
            attacks_train = precompute_attacks(N, p_grid_train, K_train, seed=current_train_seed)
            if verbose or show_progress:
                tqdm.write(f"      Refreshed training attacks at gen {gen} (seed={current_train_seed})")

        xs = es.ask()
        fits = []
        rewards = []
        for x in xs:
            S_np = _alloc(x)
            R = float(_auc_train(S_np))
            rewards.append(R)
            fits.append(-R)
            if R > best_train_seen:
                best_train_seen = R

        es.tell(xs, fits)
        if pbar is not None:
            pbar.update(len(xs))

        mean_R = float(np.mean(rewards))
        val_auc = rel_shift = mu_std = mu_range = None
        if gen % max(1, int(val_every)) == 0 or gen == 1:
            mu_eval = np.asarray(es.mean, dtype=np.float64).reshape(-1)
            mu_c = mu_eval - mu_eval.mean()
            mu_std = float(mu_c.std())
            mu_range = float(mu_c.max() - mu_c.min())
            S_eval = _alloc(mu_eval)
            val_auc = float(_auc_val(S_eval))
            rel_shift = float(np.sum(np.abs(S_eval - S_base)) / (budget_B + 1e-12))
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_S = S_eval.copy()
                best_mu = mu_eval.copy()

        iter_t = time.perf_counter() - t_iter
        total_t = time.perf_counter() - t_start
        fevals = int(es.result.evaluations)
        eta = 0.0
        if fevals > 0 and fevals < max_fevals:
            eta = max(0.0, (max_fevals - fevals) * (total_t / fevals))

        logs.append(
            dict(
                iter=gen,
                sigma=float(es.sigma),
                reward_mean=mean_R,
                reward_best_train=float(best_train_seen),
                val_auc=val_auc,
                val_auc_best=float(best_val_auc),
                rel_shift=rel_shift,
                mu_std=mu_std,
                mu_range=mu_range,
                loss=float(-mean_R),
                patience=0,
            )
        )

        if use_bar and pbar is not None:
            v_disp = f"{val_auc:.4f}" if val_auc is not None else "—"
            pbar.set_postfix(
                R=f"{mean_R:.3f}",
                val=v_disp,
                best=f"{best_val_auc:.3f}",
                eta=_fmt_dur(eta),
                refresh=False,
            )
        elif verbose and (gen <= 5 or gen % 10 == 0):
            v_str = "NA" if val_auc is None else f"{val_auc:.6f}"
            s_str = "NA" if rel_shift is None else f"{rel_shift:.4e}"
            print(
                f"  gen {gen:4d} | mean_R={mean_R:.4f} "
                f"| best_R={best_train_seen:.4f} | val={v_str} "
                f"| best_val={best_val_auc:.6f} | shift={s_str} "
                f"| sigma={float(es.sigma):.3f} | fevals={fevals}/{max_fevals} "
                f"| {iter_t:.1f}s | {total_t/60:.1f}m | eta={_fmt_dur(eta)}"
            )

        if gen % 50 == 0:
            best_S_snapshots.append((gen, best_S.copy()))

        if checkpoint_path and gen % max(1, int(checkpoint_every)) == 0:
            ckpt = Path(checkpoint_path)
            # Prefer .npz when path ends in .pt (shared sweep convention).
            np.savez(
                ckpt.with_suffix(".npz") if ckpt.suffix == ".pt" else ckpt,
                best_mu=best_mu,
                best_S=best_S,
                best_val_auc=np.asarray(best_val_auc),
                gen=np.asarray(gen),
                fevals=np.asarray(fevals),
            )
            if verbose:
                print(f"      Checkpoint saved at gen {gen} (fevals={fevals})")

    if pbar is not None:
        pbar.close()

    if not best_S_snapshots or best_S_snapshots[-1][0] != logs[-1]["iter"]:
        best_S_snapshots.append((logs[-1]["iter"], best_S.copy()))

    if checkpoint_path:
        ckpt = Path(checkpoint_path)
        np.savez(
            ckpt.with_suffix(".npz") if ckpt.suffix == ".pt" else ckpt,
            best_mu=best_mu,
            best_S=best_S,
            best_val_auc=np.asarray(best_val_auc),
            gen=np.asarray(gen),
            fevals=np.asarray(int(es.result.evaluations)),
        )

    return best_S, logs, best_S_snapshots


def _build_permutation_schedule(n_graphs: int, iters: int, seed: int) -> list[int]:
    """Deterministic sequence of graph indices: concatenated permutations."""
    rng = np.random.default_rng(seed)
    schedule: list[int] = []
    while len(schedule) < iters:
        schedule.extend(rng.permutation(n_graphs).tolist())
    return schedule[:iters]


def allocate_from_policy(
    policy: MessagePassingPolicy,
    x,
    src,
    dst,
    inv_deg,
    base_logits,
    budget_B,
    *,
    context=None,
    tau=1.0,
    sigma=0.0,
    device="cpu",
):
    """Deterministic (or noisy) residual-softmax allocation for one graph."""
    with torch.no_grad():
        mu_delta = policy(x, context=context, src=src, dst=dst, inv_deg=inv_deg)
    S_np, _, _ = allocation_from_logits(
        mu_delta, base_logits, budget_B, tau=tau, sigma=sigma, device=str(device)
    )
    return S_np


def train_gnn_reinforce_transfer(
    graph_pack,
    budget_ratio=None,
    *,
    val_realization_id=1,
    val_pack_ids=None,
    exclude_val_from_schedule=False,
    K_train=32,
    train_seed=123,
    iters=400,
    batch_size=32,
    hidden=64,
    mp_layers=3,
    lr=1e-3,
    tau=1.0,
    sigma_start=0.3,
    sigma_end=0.1,
    lambda_delta=1e-4,
    device="cuda",
    K_val=30,
    val_seed=456,
    val_every=10,
    early_stop_patience=10,
    train_refresh_every=50,
    extended_features=True,
    context_dim=0,
    context_hidden=32,
    context_embedding_dim=16,
    readout_hidden=64,
    context_metadata=None,
    checkpoint_path=None,
    checkpoint_every=50,
    verbose=True,
    show_progress=False,
    progress_desc=None,
):
    """
    Multi-graph GNN REINFORCE for within-family / multi-family transfer.

    ``graph_pack`` is a list of dicts, each with keys:
      realization_id, neighbors, L0, S_base, p_grid_train. Conditioned packs
      may additionally provide their own budget_B and normalized context.
    Optional per-entry: ``family``, ``pack_id`` (default ``{family}:{rid:02d}`` or ``r{rid:02d}``).

    Each iteration uses one graph from a deterministic permutation schedule
    (seeded by ``train_seed``).

    Validation / checkpointing:
      - Default (E3): single pack with ``realization_id == val_realization_id``;
        maximize absolute val AUC (same as before). That pack remains in the
        training schedule (legacy behavior).
      - Multi-val: pass ``val_pack_ids`` (list of pack_id strings). Maximize mean
        ``(AUC_policy - AUC_anchor)`` over that panel; early stop uses the same
        scalar (disabled when ``early_stop_patience`` is 0 / falsy).
      - Set ``exclude_val_from_schedule=True`` to keep val packs out of the
        REINFORCE schedule (required for conditioned training to avoid leakage).

    Attack caches:
      Training attacks are built lazily on first use per pack. Validation attacks
      are precomputed once for the val panel.

    Returns
    -------
    policy             : trained MessagePassingPolicy (best val weights loaded)
    logs               : per-iteration diagnostics (includes realization_id / pack_id)
    best_policy_state  : CPU state_dict of the best-val checkpoint
    """
    if not graph_pack:
        raise ValueError("graph_pack must be non-empty")

    _fmt_dur = format_duration
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    dev = torch.device(device)

    packs = []
    in_dim = None
    x_cache = {}
    wiring_cache = {}
    for i, g in enumerate(graph_pack):
        neighbors = g["neighbors"]
        L0 = g["L0"]
        S_base = g["S_base"]
        p_grid_train = g["p_grid_train"]
        rid = int(g["realization_id"])
        family = str(g.get("family", "") or "")
        pack_id = g.get("pack_id")
        if not pack_id:
            pack_id = f"{family}:{rid:02d}" if family else f"r{rid:02d}"
        if "budget_B" in g:
            budget_B = float(g["budget_B"])
        elif "budget_ratio" in g:
            budget_B = float(g["budget_ratio"]) * float(L0.sum())
        elif budget_ratio is not None:
            budget_B = float(budget_ratio) * float(L0.sum())
        else:
            raise ValueError(f"Pack {pack_id} must provide budget_B or budget_ratio")
        x_cache_key = g.get("graph_load_id")
        if x_cache_key is not None and x_cache_key in x_cache:
            x_t = x_cache[x_cache_key]
        else:
            x_np = g.get("x_np")
            if x_np is None:
                x_np = compute_node_features(neighbors, L0, extended=extended_features)
            x_np = np.asarray(x_np, dtype=np.float32)
            x_t = torch.from_numpy(x_np).to(dev)
            if x_cache_key is not None:
                x_cache[x_cache_key] = x_t
        feature_dim = int(x_t.shape[1])
        if in_dim is None:
            in_dim = feature_dim
        elif feature_dim != in_dim:
            raise ValueError("All graphs in graph_pack must share the same feature dim")
        wiring_cache_key = g.get("graph_id")
        if wiring_cache_key is not None and wiring_cache_key in wiring_cache:
            src_t, dst_t, inv_deg_t = wiring_cache[wiring_cache_key]
        else:
            if all(key in g for key in ("src", "dst", "inv_deg")):
                src, dst, inv_deg = g["src"], g["dst"], g["inv_deg"]
            else:
                src, dst, inv_deg = build_graph_wiring(neighbors)
            src_t, dst_t, inv_deg_t = src.to(dev), dst.to(dev), inv_deg.to(dev)
            if wiring_cache_key is not None:
                wiring_cache[wiring_cache_key] = (src_t, dst_t, inv_deg_t)
        context_np = g.get("context")
        if context_dim:
            if context_np is None:
                raise ValueError(f"Conditioned pack {pack_id} is missing context")
            context_np = np.asarray(context_np, dtype=np.float32)
            if context_np.shape != (int(context_dim),):
                raise ValueError(
                    f"Pack {pack_id} context has shape {context_np.shape}, "
                    f"expected {(int(context_dim),)}"
                )
            context_t = torch.from_numpy(context_np).to(dev)
        else:
            context_t = None
        packs.append(
            dict(
                pack_id=str(pack_id),
                family=family,
                realization_id=rid,
                neighbors=neighbors,
                L0=L0,
                S_base=S_base,
                budget_B=budget_B,
                budget_ratio=float(budget_B / float(L0.sum())),
                p_grid_train=p_grid_train,
                x=x_t,
                src=src_t,
                dst=dst_t,
                inv_deg=inv_deg_t,
                base_logits=make_base_logits(S_base, budget_B, tau, dev),
                context=context_t,
                N=len(neighbors),
                train_attack_seed=int(train_seed) + 1000 * i,
                attacks_train=None,
                attacks_val=None,
                anchor_val_auc=None,
            )
        )

    use_multi_val = val_pack_ids is not None
    if use_multi_val:
        wanted = [str(pid) for pid in val_pack_ids]
        if not wanted:
            raise ValueError("val_pack_ids must be non-empty when provided")
        by_id = {p["pack_id"]: p for p in packs}
        missing = [pid for pid in wanted if pid not in by_id]
        if missing:
            raise ValueError(
                f"val_pack_ids not found in graph_pack: {missing} "
                f"(have {sorted(by_id)})"
            )
        val_packs = [by_id[pid] for pid in wanted]
    else:
        val_idx = next(
            (i for i, p in enumerate(packs) if p["realization_id"] == int(val_realization_id)),
            None,
        )
        if val_idx is None:
            raise ValueError(
                f"val_realization_id={val_realization_id} not found in graph_pack "
                f"(have {[p['realization_id'] for p in packs]})"
            )
        val_packs = [packs[val_idx]]

    if exclude_val_from_schedule:
        val_id_set = {vp["pack_id"] for vp in val_packs}
        train_indices = [i for i, p in enumerate(packs) if p["pack_id"] not in val_id_set]
        if not train_indices:
            raise ValueError(
                "No training packs remain after excluding validation packs from the schedule"
            )
    else:
        train_indices = list(range(len(packs)))

    torch.manual_seed(int(train_seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(train_seed))

    policy = MessagePassingPolicy(
        neighbors=None,
        in_dim=in_dim,
        hidden=hidden,
        layers=mp_layers,
        context_dim=int(context_dim),
        context_hidden=int(context_hidden),
        context_embedding_dim=int(context_embedding_dim),
        readout_hidden=int(readout_hidden),
    ).to(dev)
    policy.zero_output_head()

    def _sigma0_alloc(pack):
        with torch.no_grad():
            mu0 = policy(
                pack["x"],
                context=pack["context"],
                src=pack["src"],
                dst=pack["dst"],
                inv_deg=pack["inv_deg"],
            )
        S0, _, _ = allocation_from_logits(
            mu0, pack["base_logits"], pack["budget_B"], tau=tau, sigma=0.0, device=str(dev)
        )
        return S0

    # Warm-start check on the first val graph (sigma=0 should match anchor).
    warm_pack = val_packs[0]
    S0_warm = _sigma0_alloc(warm_pack)
    s_base_scaled = warm_pack["S_base"] * (warm_pack["budget_B"] / warm_pack["S_base"].sum())
    rel_err = np.linalg.norm(S0_warm - s_base_scaled) / (np.linalg.norm(S0_warm) + 1e-12)
    if verbose:
        print(
            f"      [warm start] rel_error(sigma=0 vs S_base on {warm_pack['pack_id']}) = {rel_err:.3e}"
        )

    opt = torch.optim.Adam(policy.parameters(), lr=lr)

    if show_progress:
        tqdm.write(
            f"  Attack cache: lazy train K={K_train}; precompute val K={K_val} ..."
        )
    for vi, vp in enumerate(val_packs):
        vp["attacks_val"] = precompute_attacks(
            vp["N"], vp["p_grid_train"], K_val, seed=int(val_seed) + 17 * vi
        )

    def _ensure_train_attacks(pack):
        if pack["attacks_train"] is None:
            pack["attacks_train"] = precompute_attacks(
                pack["N"],
                pack["p_grid_train"],
                K_train,
                seed=pack["train_attack_seed"],
            )

    def _auc(pack, S_np, *, use_val=False):
        if use_val:
            attacks = pack["attacks_val"]
            if attacks is None:
                raise RuntimeError(f"Missing val attacks for {pack['pack_id']}")
        else:
            _ensure_train_attacks(pack)
            attacks = pack["attacks_train"]
        return estimate_auc(
            pack["neighbors"], pack["L0"], S_np, pack["p_grid_train"], attacks_by_p=attacks
        )[0]

    # Anchor AUCs on the val panel (σ=0 at init == scaled S_base).
    for vp in val_packs:
        S_anch = _sigma0_alloc(vp)
        vp["anchor_val_auc"] = float(_auc(vp, S_anch, use_val=True))

    if use_multi_val:
        best_val_score = 0.0  # mean Δ vs anchors at init
        best_val_auc = float(np.mean([vp["anchor_val_auc"] for vp in val_packs]))
    else:
        best_val_score = float(val_packs[0]["anchor_val_auc"])
        best_val_auc = best_val_score
    best_policy_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    if verbose:
        if use_multi_val:
            deltas = ", ".join(
                f"{vp['pack_id']}=0.000(anch={vp['anchor_val_auc']:.4f})" for vp in val_packs
            )
            print(f"      [anchor checkpoint] multi-val mean_Δ=0.000 | {deltas}")
        else:
            print(
                f"      [anchor checkpoint] val_auc({val_packs[0]['pack_id']})={best_val_auc:.6f}"
            )

    schedule_local = _build_permutation_schedule(len(train_indices), iters, train_seed)
    schedule = [train_indices[i] for i in schedule_local]
    best_train_seen = -1e9
    patience_count = 0
    logs = []
    t_start = time.perf_counter()

    use_bar = show_progress and iters > 1
    iter_range = range(1, iters + 1)
    if use_bar:
        iter_range = tqdm(
            iter_range,
            desc=progress_desc or "REINFORCE-transfer",
            unit="iter",
            dynamic_ncols=True,
            leave=True,
        )

    for it in iter_range:
        t_iter = time.perf_counter()
        pack = packs[schedule[it - 1]]
        rid = pack["realization_id"]
        pid = pack["pack_id"]

        if it > 1 and train_refresh_every and (it - 1) % train_refresh_every == 0:
            for p in packs:
                p["train_attack_seed"] += 1
                p["attacks_train"] = None
            if verbose or show_progress:
                tqdm.write(f"      Refreshed training attacks at iter {it}")

        frac = (it - 1) / max(1, iters - 1)
        sigma = sigma_start + frac * (sigma_end - sigma_start)

        mu_delta = policy(
            pack["x"],
            context=pack["context"],
            src=pack["src"],
            dst=pack["dst"],
            inv_deg=pack["inv_deg"],
        )
        rewards, logprobs = [], []
        for _ in range(batch_size):
            S_np, _, lp = allocation_from_logits(
                mu_delta, pack["base_logits"], pack["budget_B"], tau=tau, sigma=sigma, device=str(dev)
            )
            R = _auc(pack, S_np, use_val=False)
            rewards.append(R)
            logprobs.append(lp)
            if R > best_train_seen:
                best_train_seen = float(R)

        rewards_t = torch.tensor(rewards, device=dev, dtype=torch.float32)
        adv = rewards_t - rewards_t.mean()
        loss = -(adv.detach() * torch.stack(logprobs)).mean()
        loss = loss + lambda_delta * mu_delta.pow(2).mean()

        opt.zero_grad()
        loss.backward()
        opt.step()

        val_auc = rel_shift = mu_std = mu_range = None
        val_delta_mean = None
        if it % val_every == 0 or it == 1:
            aucs = []
            deltas = []
            shifts = []
            mu_stds = []
            mu_ranges = []
            for vp in val_packs:
                with torch.no_grad():
                    mu_eval = policy(
                        vp["x"],
                        context=vp["context"],
                        src=vp["src"],
                        dst=vp["dst"],
                        inv_deg=vp["inv_deg"],
                    )
                    mu_c = mu_eval - mu_eval.mean()
                    mu_stds.append(float(mu_c.std().item()))
                    mu_ranges.append(float((mu_c.max() - mu_c.min()).item()))

                S_eval, _, _ = allocation_from_logits(
                    mu_eval,
                    vp["base_logits"],
                    vp["budget_B"],
                    tau=tau,
                    sigma=0.0,
                    device=str(dev),
                )
                auc_v = float(_auc(vp, S_eval, use_val=True))
                aucs.append(auc_v)
                deltas.append(auc_v - float(vp["anchor_val_auc"]))
                shifts.append(
                    float(np.sum(np.abs(S_eval - vp["S_base"])) / vp["budget_B"])
                )

            val_auc = float(np.mean(aucs))
            val_delta_mean = float(np.mean(deltas))
            rel_shift = float(np.mean(shifts))
            mu_std = float(np.mean(mu_stds))
            mu_range = float(np.mean(mu_ranges))

            score = val_delta_mean if use_multi_val else val_auc
            if score > best_val_score:
                best_val_score = float(score)
                best_val_auc = float(val_auc)
                best_policy_state = {
                    k: v.detach().cpu().clone() for k, v in policy.state_dict().items()
                }
                patience_count = 0
            else:
                patience_count += 1

        iter_t = time.perf_counter() - t_iter
        total_t = time.perf_counter() - t_start
        eta = max(0.0, (iters - it) * (total_t / it))

        logs.append(
            dict(
                iter=it,
                realization_id=rid,
                pack_id=pid,
                sigma=float(sigma),
                reward_mean=float(rewards_t.mean().item()),
                reward_best_train=float(best_train_seen),
                val_auc=val_auc,
                val_auc_best=float(best_val_auc),
                val_delta_mean=val_delta_mean,
                val_delta_best=float(best_val_score) if use_multi_val else None,
                rel_shift=rel_shift,
                mu_std=mu_std,
                mu_range=mu_range,
                loss=float(loss.item()),
                patience=patience_count,
            )
        )

        if use_bar:
            if use_multi_val and val_delta_mean is not None:
                v_disp = f"Δ{val_delta_mean:.4f}"
                best_disp = f"Δ{best_val_score:.3f}"
            elif val_auc is not None:
                v_disp = f"{val_auc:.4f}"
                best_disp = f"{best_val_auc:.3f}"
            else:
                v_disp = "—"
                best_disp = f"{best_val_auc:.3f}"
            iter_range.set_postfix(
                r=rid,
                R=f"{logs[-1]['reward_mean']:.3f}",
                val=v_disp,
                best=best_disp,
                eta=_fmt_dur(eta),
                refresh=False,
            )
        elif verbose and (it <= 5 or it % 10 == 0):
            if use_multi_val:
                v_str = "NA" if val_delta_mean is None else f"Δ={val_delta_mean:.6f}"
                print(
                    f"  iter {it:4d} | {pid} | mean_R={logs[-1]['reward_mean']:.4f} "
                    f"| val={v_str} | best_Δ={best_val_score:.6f} "
                    f"| sigma={sigma:.3f} | {iter_t:.1f}s | eta={_fmt_dur(eta)}"
                )
            else:
                v_str = "NA" if val_auc is None else f"{val_auc:.6f}"
                print(
                    f"  iter {it:4d} | r{rid:02d} | mean_R={logs[-1]['reward_mean']:.4f} "
                    f"| val={v_str} | best_val={best_val_auc:.6f} "
                    f"| sigma={sigma:.3f} | {iter_t:.1f}s | eta={_fmt_dur(eta)}"
                )

        if checkpoint_path and it % checkpoint_every == 0:
            torch.save(
                dict(
                    policy=policy.state_dict(),
                    optimizer=opt.state_dict(),
                    iter=it,
                    best_val_auc=best_val_auc,
                    best_val_score=best_val_score,
                    best_policy_state=best_policy_state,
                    logs=logs,
                    schedule=schedule,
                    model_config={
                        "model_type": "conditioned_gnn" if context_dim else "gnn",
                        "in_dim": int(in_dim),
                        "hidden": int(hidden),
                        "mp_layers": int(mp_layers),
                        "context_dim": int(context_dim),
                        "context_hidden": int(context_hidden),
                        "context_embedding_dim": int(context_embedding_dim),
                        "readout_hidden": int(readout_hidden),
                    },
                    context_metadata=context_metadata,
                    val_realization_id=val_realization_id,
                    val_pack_ids=[vp["pack_id"] for vp in val_packs],
                    use_multi_val=use_multi_val,
                ),
                checkpoint_path,
            )
            if verbose:
                print(f"      Checkpoint saved to {checkpoint_path} (iter {it})")

        if early_stop_patience and patience_count >= early_stop_patience:
            if verbose:
                print(f"      Early stop at iter {it} (patience={patience_count}).")
            break

    policy.load_state_dict(best_policy_state)

    if checkpoint_path:
        torch.save(
            dict(
                policy=policy.state_dict(),
                optimizer=opt.state_dict(),
                iter=logs[-1]["iter"] if logs else 0,
                best_val_auc=best_val_auc,
                best_val_score=best_val_score,
                best_policy_state=best_policy_state,
                logs=logs,
                schedule=schedule,
                model_config={
                    "model_type": "conditioned_gnn" if context_dim else "gnn",
                    "in_dim": int(in_dim),
                    "hidden": int(hidden),
                    "mp_layers": int(mp_layers),
                    "context_dim": int(context_dim),
                    "context_hidden": int(context_hidden),
                    "context_embedding_dim": int(context_embedding_dim),
                    "readout_hidden": int(readout_hidden),
                },
                context_metadata=context_metadata,
                val_realization_id=val_realization_id,
                val_pack_ids=[vp["pack_id"] for vp in val_packs],
                use_multi_val=use_multi_val,
            ),
            checkpoint_path,
        )
        if verbose:
            print(f"      Final checkpoint saved to {checkpoint_path}")

    return policy, logs, best_policy_state
