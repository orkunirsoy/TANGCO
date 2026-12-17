"""Manifest-driven GNN+REINFORCE training on synthetic and real-world graphs."""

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
from .experiment import build_graph
from .graphs import load_edgelist_graph, sample_loads
from .synthetic_graphs import GraphJob, discover_graph_jobs
from .training import (
    train_gnn_reinforce,
    train_nognn_reinforce,
    train_sep_cmaes,
    write_train_metrics_csv,
)


@dataclass(frozen=True)
class RealWorldGraphSpec:
    family: str
    graph_type: str
    path: str

    @property
    def job_key(self) -> str:
        return self.family


@dataclass(frozen=True)
class GnnJob:
    family: str
    anchor: str
    train_seed: int
    realization_id: int | None
    edgelist_path: Path | None
    graph_type: str | None
    graph_path: Path | None

    @property
    def graph_job_key(self) -> str:
        if self.realization_id is not None:
            return f"{self.family}:{self.realization_id:02d}"
        return self.family

    @property
    def job_key(self) -> str:
        return f"{self.graph_job_key}:{self.anchor}"

    @property
    def is_real_world(self) -> bool:
        return self.realization_id is None

    def output_parts(self) -> tuple[str, ...]:
        parts: list[str] = [self.family]
        if self.realization_id is not None:
            parts.append(f"realization_{self.realization_id:02d}")
        parts.append(f"anchor_{self.anchor}")
        parts.append(f"train_seed_{self.train_seed:02d}")
        return tuple(parts)


def resolve_device(training_cfg: dict[str, Any]) -> str:
    """Use CUDA when requested and available; otherwise CPU."""
    requested = training_cfg.get("device", "cuda")
    if requested == "cuda" and torch.cuda.is_available():
        return "cuda"
    if requested == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return str(requested)


def cuda_device_name() -> str | None:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return None


def discover_real_world_specs(manifest: dict[str, Any]) -> list[RealWorldGraphSpec]:
    specs: list[RealWorldGraphSpec] = []
    for entry in manifest.get("real_world", []):
        specs.append(
            RealWorldGraphSpec(
                family=str(entry["family"]),
                graph_type=str(entry["graph_type"]),
                path=str(entry["path"]),
            )
        )
    return specs


def expand_gnn_jobs(
    manifest: dict[str, Any],
    project_root: Path,
) -> list[GnnJob]:
    training = manifest.get("training", {})
    anchors = list(training.get("anchors", ["uniform", "lrfsa"]))
    train_seeds = [int(s) for s in training.get("train_seeds", [0])]

    jobs: list[GnnJob] = []

    graphs_cfg = manifest.get("graphs")
    if graphs_cfg:
        graphs_root = project_root / graphs_cfg["root"]
        graph_jobs = discover_graph_jobs(
            graphs_root,
            families=list(graphs_cfg["families"]),
            realizations=[int(r) for r in graphs_cfg["realizations"]],
            family_globs=graphs_cfg.get("family_globs"),
        )
        for graph_job in graph_jobs:
            for anchor in anchors:
                for train_seed in train_seeds:
                    jobs.append(
                        GnnJob(
                            family=graph_job.family,
                            anchor=anchor,
                            train_seed=train_seed,
                            realization_id=graph_job.realization_id,
                            edgelist_path=graph_job.edgelist_path,
                            graph_type=None,
                            graph_path=None,
                        )
                    )

    for spec in discover_real_world_specs(manifest):
        graph_path = project_root / spec.path
        for anchor in anchors:
            for train_seed in train_seeds:
                jobs.append(
                    GnnJob(
                        family=spec.family,
                        anchor=anchor,
                        train_seed=train_seed,
                        realization_id=None,
                        edgelist_path=None,
                        graph_type=spec.graph_type,
                        graph_path=graph_path,
                    )
                )

    return jobs


def parse_gnn_only_filter(specs: list[str]) -> list[tuple[str, str | None]]:
    """
    Parse ``--only`` values.

    ``er:01`` runs both anchors; ``er:01:lrfsa`` runs one anchor.
    ``us_power`` / ``us_power:lrfsa`` work for real-world graphs.
    """
    parsed: list[tuple[str, str | None]] = []
    for spec in specs:
        parts = spec.split(":")
        if len(parts) == 1:
            parsed.append((parts[0], None))
        elif len(parts) == 2:
            family, second = parts
            if second in {"uniform", "lrfsa"}:
                parsed.append((family, second))
            else:
                parsed.append((f"{family}:{int(second):02d}", None))
        elif len(parts) == 3:
            family, rid_str, anchor = parts
            parsed.append((f"{family}:{int(rid_str):02d}", anchor))
        else:
            raise ValueError(
                f"Invalid --only value {spec!r}; expected family, family:NN, "
                f"family:anchor, or family:NN:anchor"
            )
    return parsed


def job_matches_only(job: GnnJob, only_specs: list[tuple[str, str | None]]) -> bool:
    for graph_key, anchor in only_specs:
        if job.graph_job_key != graph_key and job.family != graph_key:
            continue
        if anchor is None or job.anchor == anchor:
            return True
    return False


def result_dir(results_root: Path, job: GnnJob) -> Path:
    return results_root.joinpath(*job.output_parts())


def result_path(results_root: Path, job: GnnJob) -> Path:
    return result_dir(results_root, job) / "result.json"


def run_meta_path(results_root: Path, job: GnnJob) -> Path:
    return result_dir(results_root, job) / "run_meta.json"


def checkpoint_path(results_root: Path, job: GnnJob) -> Path:
    return result_dir(results_root, job) / "checkpoint.pt"


def allocation_path(results_root: Path, job: GnnJob) -> Path:
    return result_dir(results_root, job) / "best_S.npy"


def train_metrics_path(results_root: Path, job: GnnJob) -> Path:
    return result_dir(results_root, job) / "train_metrics.csv"


def load_graph_for_job(
    job: GnnJob,
    project_root: Path,
    data_dir: Path,
) -> tuple[list, int, list]:
    if job.is_real_world:
        if job.graph_type is None or job.graph_path is None:
            raise ValueError(f"Real-world job missing graph metadata: {job.job_key}")
        if not job.graph_path.is_file():
            raise FileNotFoundError(f"Graph file not found: {job.graph_path}")
        # Pre-cleaned edge lists (data/real/*.edgelist): load directly.
        if job.graph_type == "edgelist" or job.graph_path.suffix == ".edgelist":
            return load_edgelist_graph(job.graph_path)
        cfg = {"graph_type": job.graph_type}
        return build_graph(cfg, data_dir)

    if job.edgelist_path is None:
        raise ValueError(f"Synthetic job missing edgelist: {job.job_key}")
    return load_edgelist_graph(job.edgelist_path)


def load_seed_for_job(manifest: dict[str, Any], job: GnnJob) -> int:
    if job.is_real_world:
        rw_seeds = manifest.get("real_world_load_seeds", {})
        return int(rw_seeds.get(job.family, rw_seeds.get("default", 1042)))
    return load_seed_for_realization(manifest, int(job.realization_id))


def manifest_policy(manifest: dict[str, Any]) -> str:
    """Return ``gnn`` (default), ``nognn``, or ``cmaes`` from manifest training block."""
    policy = str(manifest.get("training", {}).get("policy", "gnn")).lower()
    if policy not in {"gnn", "nognn", "cmaes"}:
        raise ValueError(
            f"Unknown training.policy {policy!r}; expected 'gnn', 'nognn', or 'cmaes'"
        )
    return policy


def learned_method_key(policy: str) -> str:
    if policy == "nognn":
        return "learned_nognn"
    if policy == "cmaes":
        return "learned_cmaes"
    return "learned_gnn"


def training_settings(
    manifest: dict[str, Any],
    *,
    iters_override: int | None = None,
    k_train_override: int | None = None,
    k_eval_override: int | None = None,
    batch_size_override: int | None = None,
    device_override: str | None = None,
) -> dict[str, Any]:
    training = dict(manifest.get("training", {}))
    defaults = {
        "iters": 200,
        "k_train": 32,
        "batch_size": 32,
        "hidden": 64,
        "mp_layers": 3,
        "lr": 1e-3,
        "extended_features": True,
        "device": "cuda",
        "early_stop_patience": 10,
        "checkpoint_every": 50,
    }
    for key, value in defaults.items():
        training.setdefault(key, value)

    if iters_override is not None:
        training["iters"] = iters_override
    if k_train_override is not None:
        training["k_train"] = k_train_override
    if batch_size_override is not None:
        training["batch_size"] = batch_size_override
    if device_override is not None:
        training["device"] = device_override

    training["device"] = resolve_device(training)
    training["k_eval"] = int(
        k_eval_override if k_eval_override is not None else manifest.get("eval", {}).get("k_eval", 100)
    )
    return training


def run_single_job(
    job: GnnJob,
    manifest: dict[str, Any],
    project_root: Path,
    results_root: Path,
    *,
    data_dir: Path | None = None,
    training_overrides: dict[str, Any] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    condition = manifest["condition"]
    eval_cfg = manifest["eval"]
    policy = manifest_policy(manifest)
    learned_key = learned_method_key(policy)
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
    load_seed = load_seed_for_job(manifest, job)

    if data_dir is None:
        data_dir = project_root / "data"
    neighbors, n, edges = load_graph_for_job(job, project_root, data_dir)
    l0 = sample_loads(
        n,
        dist=condition["load_dist"],
        mean=float(condition.get("load_mean", 250.0)),
        seed=load_seed,
    )
    budget = float(condition["budget_ratio"]) * float(l0.sum())
    baselines = baseline_allocations(neighbors, l0, budget)
    if job.anchor not in baselines:
        raise ValueError(f"Unknown anchor {job.anchor!r}; expected one of {sorted(baselines)}")

    if verbose:
        print(
            f"  N={n}  E={len(edges)}  load={condition['load_dist']}  "
            f"B={budget:.0f}  anchor={job.anchor}  policy={policy}  "
            f"train_seed={job.train_seed}  device={training['device']}"
        )
        if training["device"] == "cuda":
            print(f"  GPU: {cuda_device_name()}")
        print("  Warming up Numba cascade kernel ...")

    indptr, indices = neighbors_to_csr(neighbors)
    _ = _simulate_cascade_csr(indptr, indices, l0, np.zeros_like(l0), np.zeros(n, dtype=np.bool_))

    if verbose:
        print(f"  Estimating training p-grid from {job.anchor} baseline ...")
    p_grid_train = auto_p_grid_train(neighbors, l0, baselines[job.anchor], K=20, seed=0)
    if verbose:
        print(f"  Training p-grid: [{p_grid_train[0]:.3f}, {p_grid_train[-1]:.3f}]")

    out_dir = result_dir(results_root, job)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = checkpoint_path(results_root, job)

    torch.manual_seed(job.train_seed)
    t0 = time.perf_counter()

    train_kwargs = dict(
        neighbors=neighbors,
        L0=l0,
        budget_B=budget,
        p_grid_train=p_grid_train,
        S_base=baselines[job.anchor],
        K_train=int(training["k_train"]),
        train_seed=job.train_seed,
        iters=int(training["iters"]),
        batch_size=int(training["batch_size"]),
        lr=float(training["lr"]),
        device=training["device"],
        checkpoint_path=str(ckpt),
        checkpoint_every=int(training["checkpoint_every"]),
        early_stop_patience=int(training["early_stop_patience"]),
        verbose=not verbose,
        show_progress=verbose,
        progress_desc=f"{job.job_key} train",
    )

    if policy == "nognn":
        best_S, logs, _ = train_nognn_reinforce(**train_kwargs)
    elif policy == "cmaes":
        best_S, logs, _ = train_sep_cmaes(**train_kwargs)
    else:
        best_S, logs, _ = train_gnn_reinforce(
            **train_kwargs,
            hidden=int(training["hidden"]),
            mp_layers=int(training["mp_layers"]),
            extended_features=bool(training["extended_features"]),
            post_training_anchor=manifest["training"].get("post_training_anchor", False),
            p_grid_refresh_every=50,
        )
    train_seconds = time.perf_counter() - t0
    metrics_path = train_metrics_path(results_root, job)
    write_train_metrics_csv(metrics_path, logs)

    s_methods = {**baselines, learned_key: best_S}
    if verbose:
        print(f"  Evaluating {len(s_methods)} methods (K={training['k_eval']}) ...")

    t_eval = time.perf_counter()
    results = evaluate_all_methods(
        neighbors,
        l0,
        budget,
        s_methods,
        p_grid_eval=p_grid_eval,
        K_eval=int(training["k_eval"]),
        seed=attack_seed,
        record_cascade_stats=True,
        verbose=not verbose,
        show_progress=verbose,
        progress_desc=f"{job.job_key} eval",
    )
    # Use the same simulation and redistribution settings as the reporting pass.
    selection = evaluate_all_methods(
        neighbors, l0, budget, s_methods, p_grid_eval=p_grid_eval,
        K_eval=int(training["k_eval"]), seed=20261004,
        record_cascade_stats=False, verbose=False,
    )
    eval_seconds = time.perf_counter() - t_eval
    wall_seconds = time.perf_counter() - t0

    out: dict[str, Any] = {}
    for method, res in results.items():
        out[method] = {
            "selection_auc": float(selection[method]["auc"]),
            "auc": float(res["auc"]),
            "p_star": float(res["p_star"]) if res["p_star"] is not None else None,
            "curve": curve_to_serialisable(res["curve"]),
            "mean_rounds": curve_to_serialisable(res.get("mean_rounds", {})),
            "mean_late_frac": curve_to_serialisable(res.get("mean_late_frac", {})),
        }

    meta = {
        "job_key": job.job_key,
        "graph_job_key": job.graph_job_key,
        "family": job.family,
        "realization_id": job.realization_id,
        "anchor": job.anchor,
        "policy": policy,
        "train_seed": job.train_seed,
        "is_real_world": job.is_real_world,
        "edgelist_path": (
            str(job.edgelist_path.relative_to(project_root))
            if job.edgelist_path is not None
            else None
        ),
        "graph_path": (
            str(job.graph_path.relative_to(project_root))
            if job.graph_path is not None
            else None
        ),
        "hostname": socket.gethostname(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": wall_seconds,
        "train_seconds": train_seconds,
        "eval_seconds": eval_seconds,
        "condition": condition,
        "training": training,
        "load_seed": load_seed,
        "selection_seed": 20261004,
        "anchor_val_auc": logs[-1].get("anchor_val_auc") if logs else None,
        "attack_seed": attack_seed,
        "k_eval": int(training["k_eval"]),
        "p_grid_eval": p_grid_eval.tolist(),
        "p_grid_train": p_grid_train.tolist(),
        "n_nodes": n,
        "n_edges": len(edges),
        "device": training["device"],
        "cuda_device": cuda_device_name(),
        "final_train_iter": logs[-1]["iter"] if logs else None,
        "best_val_auc": logs[-1]["val_auc_best"] if logs else None,
        "train_metrics_file": "train_metrics.csv",
        "n_train_metric_rows": len(logs),
    }

    with result_path(results_root, job).open("w") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    with run_meta_path(results_root, job).open("w") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")
    np.save(allocation_path(results_root, job), best_S)

    if verbose:
        learned_auc = out[learned_key]["auc"]
        anchor_auc = out[job.anchor]["auc"]
        print(
            f"  Done in {wall_seconds:.1f}s — "
            f"{learned_key}={learned_auc:.4f}  {job.anchor}={anchor_auc:.4f}  "
            f"Δ={learned_auc - anchor_auc:+.4f}"
        )

    return out


def run_manifest(
    manifest_path: Path,
    project_root: Path,
    results_root: Path,
    *,
    skip_existing: bool = False,
    only: list[str] | None = None,
    anchors_filter: list[str] | None = None,
    train_seeds_filter: list[int] | None = None,
    data_dir: Path | None = None,
    training_overrides: dict[str, Any] | None = None,
    dry_run: bool = False,
    verbose: bool = True,
) -> list[GnnJob]:
    manifest = load_manifest(manifest_path)
    jobs = expand_gnn_jobs(manifest, project_root)

    if anchors_filter:
        allowed = set(anchors_filter)
        jobs = [j for j in jobs if j.anchor in allowed]
        if not jobs:
            raise ValueError(f"No jobs matched --anchors {anchors_filter}")

    if only:
        only_specs = parse_gnn_only_filter(only)
        jobs = [j for j in jobs if job_matches_only(j, only_specs)]
        if not jobs:
            raise ValueError(f"No jobs matched --only {only}")

    if train_seeds_filter is not None:
        allowed_seeds = {int(s) for s in train_seeds_filter}
        jobs = [j for j in jobs if j.train_seed in allowed_seeds]
        if not jobs:
            raise ValueError(f"No jobs matched --train-seeds {train_seeds_filter}")

    if verbose:
        print(f"Manifest: {manifest_path}")
        print(f"Project root: {project_root.resolve()}")
        print(f"Results root: {results_root.resolve()}")
        print(f"Policy: {manifest_policy(manifest)}")
        print(f"Jobs: {len(jobs)}")
        device = resolve_device(manifest.get("training", {}))
        print(f"Device: {device}" + (f" ({cuda_device_name()})" if device == "cuda" else ""))

    ran: list[GnnJob] = []
    for i, job in enumerate(jobs, start=1):
        rpath = result_path(results_root, job)
        if skip_existing and rpath.exists():
            if verbose:
                print(f"[{i}/{len(jobs)}] SKIP {job.job_key} (exists)")
            continue

        if verbose:
            print(f"[{i}/{len(jobs)}] RUN  {job.job_key}")
            if job.edgelist_path is not None:
                print(f"  graph: {job.edgelist_path}")
            elif job.graph_path is not None:
                print(f"  graph: {job.graph_path}")

        if dry_run:
            continue

        run_single_job(
            job,
            manifest,
            project_root,
            results_root,
            data_dir=data_dir,
            training_overrides=training_overrides,
            verbose=verbose,
        )
        ran.append(job)

    if dry_run and verbose:
        print("Dry run complete — no training executed.")

    return ran
