"""Manifest-driven baseline cascade evaluation on synthetic graphs."""

from __future__ import annotations

import json
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .baselines import baseline_allocations
from .cascade import _simulate_cascade_csr
from .eval_methods import evaluate_all_methods
from .graphs import load_edgelist_graph, sample_loads
from .csr import neighbors_to_csr
from .synthetic_graphs import GraphJob, discover_graph_jobs, parse_only_filter


def load_manifest(path: Path) -> dict[str, Any]:
    path = Path(path)
    with path.open() as fh:
        if path.suffix in {".yaml", ".yml"}:
            try:
                import yaml
            except ImportError as exc:
                raise ImportError(
                    "PyYAML is required for YAML manifests. "
                    "Install with `pip install pyyaml` or use a .json manifest."
                ) from exc
            return yaml.safe_load(fh)
        return json.load(fh)


def p_grid_from_manifest(eval_cfg: dict[str, Any]) -> np.ndarray:
    if "p_grid" in eval_cfg:
        grid = eval_cfg["p_grid"]
        if len(grid) == 3 and all(isinstance(x, (int, float)) for x in grid):
            return np.linspace(float(grid[0]), float(grid[1]), int(grid[2]))
        return np.asarray(grid, dtype=np.float64)
    return np.linspace(
        float(eval_cfg.get("p_min", 0.0)),
        float(eval_cfg.get("p_max", 0.5)),
        int(eval_cfg.get("p_points", 101)),
    )


def load_seed_for_realization(manifest: dict[str, Any], realization_id: int) -> int:
    seeds = manifest.get("load_seeds", {})
    if "formula" in seeds and "base + realization_id" in seeds["formula"]:
        return int(seeds.get("base", 1000)) + realization_id
    if "per_realization" in seeds:
        return int(seeds["per_realization"].get(f"{realization_id:02d}", seeds.get("default", 1000)))
    return int(seeds.get("base", 1000)) + realization_id


def result_path(results_root: Path, job: GraphJob) -> Path:
    return results_root / job.family / job.result_dir_name / "result.json"


def run_meta_path(results_root: Path, job: GraphJob) -> Path:
    return results_root / job.family / job.result_dir_name / "run_meta.json"


def curve_to_serialisable(curve: dict) -> dict[str, float]:
    return {str(k): float(v) for k, v in curve.items()}


def run_single_job(
    job: GraphJob,
    manifest: dict[str, Any],
    project_root: Path,
    results_root: Path,
    *,
    k_eval_override: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    condition = manifest["condition"]
    eval_cfg = manifest["eval"]
    k_eval = int(k_eval_override if k_eval_override is not None else eval_cfg.get("k_eval", 50))
    p_grid = p_grid_from_manifest(eval_cfg)
    attack_seed = int(eval_cfg.get("attack_seed", 999))

    load_seed = load_seed_for_realization(manifest, job.realization_id)
    neighbors, n, edges = load_edgelist_graph(job.edgelist_path)
    l0 = sample_loads(
        n,
        dist=condition["load_dist"],
        mean=float(condition.get("load_mean", 250.0)),
        seed=load_seed,
    )
    budget = float(condition["budget_ratio"]) * float(l0.sum())
    baselines = baseline_allocations(neighbors, l0, budget)

    if verbose:
        print(
            f"  N={n}  E={len(edges)}  load={condition['load_dist']}  "
            f"B={budget:.0f}  K={k_eval}  |p|={len(p_grid)}"
        )
        print("  Warming up Numba cascade kernel ...")
    indptr, indices = neighbors_to_csr(neighbors)
    _ = _simulate_cascade_csr(indptr, indices, l0, np.zeros_like(l0), np.zeros(n, dtype=np.bool_))

    t0 = time.perf_counter()
    results = evaluate_all_methods(
        neighbors,
        l0,
        budget,
        baselines,
        p_grid_eval=p_grid,
        K_eval=k_eval,
        seed=attack_seed,
        record_cascade_stats=True,
        verbose=verbose,
        show_progress=verbose,
        progress_desc=f"{job.job_key}",
    )
    wall_seconds = time.perf_counter() - t0

    out: dict[str, Any] = {}
    for method, res in results.items():
        out[method] = {
            "auc": float(res["auc"]),
            "p_star": float(res["p_star"]) if res["p_star"] is not None else None,
            "curve": curve_to_serialisable(res["curve"]),
            "mean_rounds": curve_to_serialisable(res.get("mean_rounds", {})),
            "mean_late_frac": curve_to_serialisable(res.get("mean_late_frac", {})),
        }

    meta = {
        "job_key": job.job_key,
        "family": job.family,
        "realization_id": job.realization_id,
        "edgelist_path": str(job.edgelist_path.relative_to(project_root)),
        "hostname": socket.gethostname(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": wall_seconds,
        "condition": condition,
        "load_seed": load_seed,
        "attack_seed": attack_seed,
        "k_eval": k_eval,
        "p_grid": p_grid.tolist(),
        "n_nodes": n,
        "n_edges": len(edges),
    }

    out_dir = result_path(results_root, job).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    with result_path(results_root, job).open("w") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    with run_meta_path(results_root, job).open("w") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")

    if verbose:
        best = max(out.items(), key=lambda kv: kv[1]["auc"])
        print(f"  Done in {wall_seconds:.1f}s — best={best[0]} AUC={best[1]['auc']:.4f}")

    return out


def run_manifest(
    manifest_path: Path,
    project_root: Path,
    results_root: Path,
    *,
    skip_existing: bool = False,
    only: list[str] | None = None,
    k_eval_override: int | None = None,
    dry_run: bool = False,
    verbose: bool = True,
) -> list[GraphJob]:
    manifest = load_manifest(manifest_path)
    graphs_cfg = manifest["graphs"]
    graphs_root = project_root / graphs_cfg["root"]
    jobs = discover_graph_jobs(
        graphs_root,
        families=list(graphs_cfg["families"]),
        realizations=[int(r) for r in graphs_cfg["realizations"]],
        family_globs=graphs_cfg.get("family_globs"),
    )

    if only:
        allowed = parse_only_filter(only)
        jobs = [j for j in jobs if j.job_key in allowed]
        if not jobs:
            raise ValueError(f"No jobs matched --only {only}")

    if verbose:
        print(f"Manifest: {manifest_path}")
        print(f"Project root: {project_root.resolve()}")
        print(f"Results root: {results_root.resolve()}")
        print(f"Jobs: {len(jobs)}")

    ran: list[GraphJob] = []
    for i, job in enumerate(jobs, start=1):
        rpath = result_path(results_root, job)
        if skip_existing and rpath.exists():
            if verbose:
                print(f"[{i}/{len(jobs)}] SKIP {job.job_key} (exists)")
            continue

        if verbose:
            print(f"[{i}/{len(jobs)}] RUN  {job.job_key}")
            print(f"  graph: {job.edgelist_path}")

        if dry_run:
            continue

        run_single_job(
            job,
            manifest,
            project_root,
            results_root,
            k_eval_override=k_eval_override,
            verbose=verbose,
        )
        ran.append(job)

    if dry_run and verbose:
        print("Dry run complete — no simulations executed.")

    return ran
