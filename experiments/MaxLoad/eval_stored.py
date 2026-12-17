"""Score stored random-trained allocations under max-load failures.

Reads ``best_S.npy`` from the existing uniform-load, B = 0.75 runs.
Does not train and does not write outside this folder.
"""

from __future__ import annotations

import json
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from patches import apply_patches, set_current_loads


def _curve(curve: dict) -> dict[str, float]:
    return {str(k): float(v) for k, v in curve.items()}


def _load_allocation(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    return np.load(path)


def run_eval_stored(
    manifest_path: Path,
    project_root: Path,
    results_root: Path,
    *,
    stored_root: Path | None = None,
    data_dir: Path | None = None,
    only: list[str] | None = None,
    skip_existing: bool = False,
    dry_run: bool = False,
    verbose: bool = True,
) -> None:
    from tangco.engine.baseline_sweep import load_seed_for_realization, p_grid_from_manifest
    from tangco.engine.baselines import baseline_allocations
    from tangco.engine.eval_methods import evaluate_all_methods
    from tangco.engine.gnn_sweep import (
        expand_gnn_jobs,
        job_matches_only,
        load_graph_for_job,
        load_manifest,
        load_seed_for_job,
        parse_gnn_only_filter,
    )
    from tangco.engine.graphs import sample_loads

    apply_patches()
    manifest = load_manifest(manifest_path)
    jobs = expand_gnn_jobs(manifest, project_root)
    if only:
        jobs = [j for j in jobs if job_matches_only(j, parse_gnn_only_filter(only))]

    graphs = []
    seen: set[str] = set()
    for job in jobs:
        key = job.graph_job_key
        if key in seen:
            continue
        seen.add(key)
        graphs.append(job)

    if stored_root is None:
        stored_root = project_root / "results" / "gnn_uniform_B075"
    stored_root = Path(stored_root)
    if data_dir is None:
        data_dir = project_root / "data"

    condition = manifest["condition"]
    eval_cfg = manifest["eval"]
    p_grid = p_grid_from_manifest(eval_cfg)
    if verbose:
        print(f"Stored allocations: {stored_root}")
        print(f"Graphs: {len(graphs)}")

    for i, job in enumerate(graphs, start=1):
        gid = job.graph_job_key.replace(":", "_")
        out_dir = results_root / gid
        out_path = out_dir / "result.json"
        if skip_existing and out_path.exists():
            if verbose:
                print(f"[{i}/{len(graphs)}] SKIP {gid}")
            continue
        if verbose:
            print(f"[{i}/{len(graphs)}] EVAL {gid}")
        if dry_run:
            continue

        neighbors, n, edges = load_graph_for_job(job, project_root, data_dir)
        if job.realization_id is None:
            load_seed = load_seed_for_job(manifest, job)
        else:
            load_seed = load_seed_for_realization(manifest, int(job.realization_id))
        l0 = sample_loads(
            n,
            dist=condition["load_dist"],
            mean=float(condition.get("load_mean", 250.0)),
            seed=load_seed,
        )
        set_current_loads(l0)
        budget = float(condition["budget_ratio"]) * float(l0.sum())
        methods = dict(baseline_allocations(neighbors, l0, budget))

        missing = []
        for anchor in ("uniform", "lrfsa"):
            for seed in (0, 1, 2, 3, 4):
                if job.realization_id is None:
                    alloc_path = stored_root / job.family / f"anchor_{anchor}" / f"train_seed_{seed:02d}" / "best_S.npy"
                else:
                    alloc_path = (
                        stored_root
                        / job.family
                        / f"realization_{int(job.realization_id):02d}"
                        / f"anchor_{anchor}"
                        / f"train_seed_{seed:02d}"
                        / "best_S.npy"
                    )
                spare = _load_allocation(alloc_path)
                if spare is None:
                    missing.append(str(alloc_path))
                    continue
                if spare.shape[0] != n:
                    raise ValueError(f"{alloc_path} has length {spare.shape[0]}, graph has {n}")
                methods[f"random_trained_{anchor}_s{seed:02d}"] = spare

        if missing:
            raise RuntimeError(f"{gid} is missing {len(missing)} stored allocations, first: {missing[0]}")

        results = evaluate_all_methods(
            neighbors,
            l0,
            budget,
            methods,
            p_grid_eval=p_grid,
            K_eval=1,
            seed=0,
            record_cascade_stats=False,
            verbose=not verbose,
            show_progress=verbose,
            progress_desc=gid,
        )
        out: dict[str, Any] = {}
        for name, res in results.items():
            out[name] = {
                "auc": float(res["auc"]),
                "p_star": float(res["p_star"]) if res["p_star"] is not None else None,
                "curve": _curve(res["curve"]),
            }
        meta = {
            "graph_id": gid,
            "family": job.family,
            "realization_id": job.realization_id,
            "hostname": socket.gethostname(),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "condition": condition,
            "load_seed": load_seed,
            "attack": "maxload",
            "n_nodes": n,
            "n_edges": len(edges),
            "stored_root": str(stored_root),
            "n_methods": len(out),
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2) + "\n")
        (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        if verbose:
            print(f"  wrote {out_path}")
