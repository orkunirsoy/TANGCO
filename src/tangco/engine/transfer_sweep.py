"""Within-family transfer sweep: train one shared GNN on 8 realizations, eval on 2 held-out."""

from __future__ import annotations

import json
import socket
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .baseline_sweep import (
    curve_to_serialisable,
    load_manifest,
    load_seed_for_realization,
    p_grid_from_manifest,
)
from .baselines import baseline_allocations
from .cascade import _simulate_cascade_csr
from .csr import neighbors_to_csr
from .eval_methods import evaluate_all_methods
from .evaluation import auto_p_grid_train
from .gnn_sweep import cuda_device_name, resolve_device, training_settings
from .graphs import compute_node_features, load_edgelist_graph, sample_loads
from .policy import build_graph_wiring
from .synthetic_graphs import discover_graph_jobs
from .training import (
    allocate_from_policy,
    train_gnn_reinforce_transfer,
    write_train_metrics_csv,
)
from .allocation import make_base_logits


@dataclass(frozen=True)
class TransferJob:
    family: str
    anchor: str
    train_seed: int

    @property
    def job_key(self) -> str:
        return f"{self.family}:{self.anchor}:seed{self.train_seed:02d}"

    def output_parts(self) -> tuple[str, ...]:
        return (
            self.family,
            f"anchor_{self.anchor}",
            f"train_seed_{self.train_seed:02d}",
        )


def transfer_split(manifest: dict[str, Any]) -> tuple[list[int], list[int]]:
    split = manifest.get("split", {})
    train_ids = [int(r) for r in split.get("train_realizations", list(range(1, 9)))]
    test_ids = [int(r) for r in split.get("test_realizations", [9, 10])]
    if not train_ids or not test_ids:
        raise ValueError("split.train_realizations and split.test_realizations must be non-empty")
    overlap = set(train_ids) & set(test_ids)
    if overlap:
        raise ValueError(f"train/test realization overlap: {sorted(overlap)}")
    return train_ids, test_ids


def expand_transfer_jobs(manifest: dict[str, Any]) -> list[TransferJob]:
    training = manifest.get("training", {})
    anchors = list(training.get("anchors", ["uniform", "lrfsa"]))
    train_seeds = [int(s) for s in training.get("train_seeds", [0])]
    families = list(manifest["graphs"]["families"])
    jobs: list[TransferJob] = []
    for family in families:
        for anchor in anchors:
            for train_seed in train_seeds:
                jobs.append(TransferJob(family=family, anchor=anchor, train_seed=train_seed))
    return jobs


def parse_transfer_only_filter(specs: list[str]) -> list[tuple[str, str | None]]:
    """Parse ``--only``: ``er``, ``er:lrfsa``, ``powerlaw_cm:uniform``."""
    parsed: list[tuple[str, str | None]] = []
    for spec in specs:
        parts = spec.split(":")
        if len(parts) == 1:
            parsed.append((parts[0], None))
        elif len(parts) == 2:
            family, second = parts
            if second not in {"uniform", "lrfsa"}:
                raise ValueError(
                    f"Invalid --only value {spec!r}; expected family or family:anchor"
                )
            parsed.append((family, second))
        else:
            raise ValueError(
                f"Invalid --only value {spec!r}; expected family or family:anchor"
            )
    return parsed


def transfer_job_matches_only(
    job: TransferJob, only_specs: list[tuple[str, str | None]]
) -> bool:
    for family, anchor in only_specs:
        if job.family != family:
            continue
        if anchor is None or job.anchor == anchor:
            return True
    return False


def result_dir(results_root: Path, job: TransferJob) -> Path:
    return results_root.joinpath(*job.output_parts())


def result_path(results_root: Path, job: TransferJob) -> Path:
    return result_dir(results_root, job) / "result.json"


def run_meta_path(results_root: Path, job: TransferJob) -> Path:
    return result_dir(results_root, job) / "run_meta.json"


def checkpoint_path(results_root: Path, job: TransferJob) -> Path:
    return result_dir(results_root, job) / "checkpoint.pt"


def train_metrics_path(results_root: Path, job: TransferJob) -> Path:
    return result_dir(results_root, job) / "train_metrics.csv"


def allocation_path(results_root: Path, job: TransferJob, realization_id: int) -> Path:
    return result_dir(results_root, job) / f"best_S_r{realization_id:02d}.npy"


def _edgelist_index(
    project_root: Path, manifest: dict[str, Any]
) -> dict[tuple[str, int], Path]:
    graphs_cfg = manifest["graphs"]
    graphs_root = project_root / graphs_cfg["root"]
    all_ids = sorted(
        set(int(r) for r in graphs_cfg["realizations"])
        | set(transfer_split(manifest)[0])
        | set(transfer_split(manifest)[1])
    )
    jobs = discover_graph_jobs(
        graphs_root,
        families=list(graphs_cfg["families"]),
        realizations=all_ids,
        family_globs=graphs_cfg.get("family_globs"),
    )
    return {(j.family, j.realization_id): j.edgelist_path for j in jobs}


def _load_realization(
    *,
    family: str,
    realization_id: int,
    edgelist_path: Path,
    manifest: dict[str, Any],
    anchor: str,
    load_seed: int | None = None,
) -> dict[str, Any]:
    condition = manifest["condition"]
    neighbors, n, edges = load_edgelist_graph(edgelist_path)
    if load_seed is None:
        load_seed = load_seed_for_realization(manifest, realization_id)
    l0 = sample_loads(
        n,
        dist=condition["load_dist"],
        mean=float(condition.get("load_mean", 250.0)),
        seed=load_seed,
    )
    budget = float(condition["budget_ratio"]) * float(l0.sum())
    baselines = baseline_allocations(neighbors, l0, budget)
    if anchor not in baselines:
        raise ValueError(f"Unknown anchor {anchor!r}; expected one of {sorted(baselines)}")
    p_grid_train = auto_p_grid_train(neighbors, l0, baselines[anchor], K=20, seed=0)
    return dict(
        realization_id=realization_id,
        neighbors=neighbors,
        L0=l0,
        S_base=baselines[anchor],
        baselines=baselines,
        budget_B=budget,
        p_grid_train=p_grid_train,
        n_nodes=n,
        n_edges=len(edges),
        load_seed=load_seed,
        edgelist_path=edgelist_path,
    )


def run_single_transfer_job(
    job: TransferJob,
    manifest: dict[str, Any],
    project_root: Path,
    results_root: Path,
    *,
    edgelist_by_key: dict[tuple[str, int], Path] | None = None,
    training_overrides: dict[str, Any] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    condition = manifest["condition"]
    eval_cfg = manifest["eval"]
    train_ids, test_ids = transfer_split(manifest)
    overrides = training_overrides or {}
    training = training_settings(
        manifest,
        iters_override=overrides.get("iters"),
        k_train_override=overrides.get("k_train"),
        k_eval_override=overrides.get("k_eval"),
        batch_size_override=overrides.get("batch_size"),
        device_override=overrides.get("device"),
    )

    p_grid_eval = p_grid_from_manifest(eval_cfg)
    attack_seed = int(eval_cfg.get("attack_seed", 999))
    budget_ratio = float(condition["budget_ratio"])
    val_realization_id = int(manifest.get("split", {}).get("val_realization_id", train_ids[0]))

    if edgelist_by_key is None:
        edgelist_by_key = _edgelist_index(project_root, manifest)

    needed_ids = sorted(set(train_ids) | set(test_ids))
    loaded: dict[int, dict[str, Any]] = {}
    for rid in needed_ids:
        key = (job.family, rid)
        if key not in edgelist_by_key:
            raise FileNotFoundError(f"Missing edgelist for {job.family} realization {rid:02d}")
        loaded[rid] = _load_realization(
            family=job.family,
            realization_id=rid,
            edgelist_path=edgelist_by_key[key],
            manifest=manifest,
            anchor=job.anchor,
        )

    # Numba warm-up on first train graph
    g0 = loaded[train_ids[0]]
    if verbose:
        print(
            f"  family={job.family}  anchor={job.anchor}  train_seed={job.train_seed}  "
            f"device={training['device']}  train={train_ids}  test={test_ids}"
        )
        if training["device"] == "cuda":
            print(f"  GPU: {cuda_device_name()}")
        print("  Warming up Numba cascade kernel ...")
    indptr, indices = neighbors_to_csr(g0["neighbors"])
    _ = _simulate_cascade_csr(
        indptr, indices, g0["L0"], np.zeros_like(g0["L0"]), np.zeros(g0["n_nodes"], dtype=np.bool_)
    )

    graph_pack = [
        dict(
            realization_id=rid,
            neighbors=loaded[rid]["neighbors"],
            L0=loaded[rid]["L0"],
            S_base=loaded[rid]["S_base"],
            p_grid_train=loaded[rid]["p_grid_train"],
        )
        for rid in train_ids
    ]

    out_dir = result_dir(results_root, job)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = checkpoint_path(results_root, job)

    torch.manual_seed(job.train_seed)
    t0 = time.perf_counter()
    policy, logs, _best_state = train_gnn_reinforce_transfer(
        graph_pack,
        budget_ratio,
        val_realization_id=val_realization_id,
        K_train=int(training["k_train"]),
        train_seed=job.train_seed,
        iters=int(training["iters"]),
        batch_size=int(training["batch_size"]),
        hidden=int(training["hidden"]),
        mp_layers=int(training["mp_layers"]),
        lr=float(training["lr"]),
        device=training["device"],
        early_stop_patience=int(training["early_stop_patience"]),
        checkpoint_path=str(ckpt),
        checkpoint_every=int(training["checkpoint_every"]),
        extended_features=bool(training["extended_features"]),
        verbose=not verbose,
        show_progress=verbose,
        progress_desc=f"{job.job_key} train",
    )
    train_seconds = time.perf_counter() - t0
    write_train_metrics_csv(train_metrics_path(results_root, job), logs)

    # Build device tensors for allocation on any realization
    device = training["device"]
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    dev = torch.device(device)
    policy = policy.to(dev)

    def _alloc_for(rid: int) -> np.ndarray:
        g = loaded[rid]
        x_np = compute_node_features(
            g["neighbors"], g["L0"], extended=bool(training["extended_features"])
        )
        src, dst, inv_deg = build_graph_wiring(g["neighbors"])
        x = torch.from_numpy(x_np).to(dev)
        base_logits = make_base_logits(g["S_base"], g["budget_B"], 1.0, dev)
        return allocate_from_policy(
            policy,
            x,
            src.to(dev),
            dst.to(dev),
            inv_deg.to(dev),
            base_logits,
            g["budget_B"],
            tau=1.0,
            sigma=0.0,
            device=str(dev),
        )

    # Train-diag on val realization
    train_diag_S = _alloc_for(val_realization_id)
    train_diag_methods = {
        **loaded[val_realization_id]["baselines"],
        "learned_gnn": train_diag_S,
    }
    if verbose:
        print(f"  Evaluating train-diag r{val_realization_id:02d} + test {test_ids} ...")

    t_eval = time.perf_counter()
    train_diag_eval = evaluate_all_methods(
        loaded[val_realization_id]["neighbors"],
        loaded[val_realization_id]["L0"],
        loaded[val_realization_id]["budget_B"],
        train_diag_methods,
        p_grid_eval=p_grid_eval,
        K_eval=int(training["k_eval"]),
        seed=attack_seed,
        record_cascade_stats=True,
        verbose=not verbose,
        show_progress=verbose,
        progress_desc=f"{job.job_key} diag",
    )

    test_out: dict[str, Any] = {}
    test_aucs: list[float] = []
    for rid in test_ids:
        S = _alloc_for(rid)
        np.save(allocation_path(results_root, job, rid), S)
        s_methods = {**loaded[rid]["baselines"], "learned_gnn": S}
        results = evaluate_all_methods(
            loaded[rid]["neighbors"],
            loaded[rid]["L0"],
            loaded[rid]["budget_B"],
            s_methods,
            p_grid_eval=p_grid_eval,
            K_eval=int(training["k_eval"]),
            seed=attack_seed,
            record_cascade_stats=True,
            verbose=not verbose,
            show_progress=verbose,
            progress_desc=f"{job.job_key} r{rid:02d}",
        )
        cell: dict[str, Any] = {}
        for method, res in results.items():
            cell[method] = {
                "auc": float(res["auc"]),
                "p_star": float(res["p_star"]) if res["p_star"] is not None else None,
                "curve": curve_to_serialisable(res["curve"]),
                "mean_rounds": curve_to_serialisable(res.get("mean_rounds", {})),
                "mean_late_frac": curve_to_serialisable(res.get("mean_late_frac", {})),
            }
        key = f"r{rid:02d}"
        test_out[key] = cell
        test_aucs.append(float(cell["learned_gnn"]["auc"]))

    eval_seconds = time.perf_counter() - t_eval
    wall_seconds = time.perf_counter() - t0

    train_diag_serial: dict[str, Any] = {}
    for method, res in train_diag_eval.items():
        train_diag_serial[method] = {
            "auc": float(res["auc"]),
            "p_star": float(res["p_star"]) if res["p_star"] is not None else None,
            "curve": curve_to_serialisable(res["curve"]),
        }

    out = {
        "experiment": "within_family_transfer",
        "split": {"train": train_ids, "test": test_ids, "val": val_realization_id},
        "test": test_out,
        "test_mean_auc": float(np.mean(test_aucs)) if test_aucs else None,
        "train_diag": {
            "realization_id": val_realization_id,
            "methods": train_diag_serial,
        },
    }

    meta = {
        "experiment": "within_family_transfer",
        "schedule": "permutation_cycle",
        "job_key": job.job_key,
        "family": job.family,
        "anchor": job.anchor,
        "train_seed": job.train_seed,
        "split": {"train": train_ids, "test": test_ids, "val": val_realization_id},
        "hostname": socket.gethostname(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": wall_seconds,
        "train_seconds": train_seconds,
        "eval_seconds": eval_seconds,
        "condition": condition,
        "training": training,
        "attack_seed": attack_seed,
        "k_eval": int(training["k_eval"]),
        "p_grid_eval": p_grid_eval.tolist(),
        "device": training["device"],
        "cuda_device": cuda_device_name(),
        "final_train_iter": logs[-1]["iter"] if logs else None,
        "best_val_auc": logs[-1]["val_auc_best"] if logs else None,
        "train_metrics_file": "train_metrics.csv",
        "n_train_metric_rows": len(logs),
        "test_allocations": [f"best_S_r{rid:02d}.npy" for rid in test_ids],
    }

    with result_path(results_root, job).open("w") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    with run_meta_path(results_root, job).open("w") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")

    if verbose:
        mean_auc = out["test_mean_auc"]
        print(
            f"  Done in {wall_seconds:.1f}s — test_mean_auc={mean_auc:.4f}  "
            f"diag_r{val_realization_id:02d}={train_diag_serial['learned_gnn']['auc']:.4f}"
        )
    return out


def run_transfer_manifest(
    manifest_path: Path,
    project_root: Path,
    results_root: Path,
    *,
    skip_existing: bool = False,
    only: list[str] | None = None,
    anchors_filter: list[str] | None = None,
    training_overrides: dict[str, Any] | None = None,
    dry_run: bool = False,
    verbose: bool = True,
) -> list[TransferJob]:
    manifest = load_manifest(manifest_path)
    jobs = expand_transfer_jobs(manifest)

    if anchors_filter:
        allowed = set(anchors_filter)
        jobs = [j for j in jobs if j.anchor in allowed]
        if not jobs:
            raise ValueError(f"No jobs matched --anchors {anchors_filter}")

    if only:
        only_specs = parse_transfer_only_filter(only)
        jobs = [j for j in jobs if transfer_job_matches_only(j, only_specs)]
        if not jobs:
            raise ValueError(f"No jobs matched --only {only}")

    if verbose:
        train_ids, test_ids = transfer_split(manifest)
        print(f"Manifest: {manifest_path}")
        print(f"Project root: {project_root.resolve()}")
        print(f"Results root: {results_root.resolve()}")
        print(f"Experiment: within_family_transfer  train={train_ids}  test={test_ids}")
        print(f"Jobs: {len(jobs)}")
        device = resolve_device(manifest.get("training", {}))
        print(f"Device: {device}" + (f" ({cuda_device_name()})" if device == "cuda" else ""))

    edgelist_by_key = _edgelist_index(project_root, manifest)
    ran: list[TransferJob] = []
    for i, job in enumerate(jobs, start=1):
        rpath = result_path(results_root, job)
        if skip_existing and rpath.exists():
            if verbose:
                print(f"[{i}/{len(jobs)}] SKIP {job.job_key} (exists)")
            continue

        if verbose:
            print(f"[{i}/{len(jobs)}] RUN  {job.job_key}")

        if dry_run:
            continue

        run_single_transfer_job(
            job,
            manifest,
            project_root,
            results_root,
            edgelist_by_key=edgelist_by_key,
            training_overrides=training_overrides,
            verbose=verbose,
        )
        ran.append(job)

    if dry_run and verbose:
        print(f"Dry run: would execute {len(jobs)} jobs")
    return ran
