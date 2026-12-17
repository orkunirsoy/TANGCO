"""Re-score stored K=3 allocations (and the four stock heuristics) under a new cascade."""

from __future__ import annotations

import json
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from patches import apply_patches, graph_id_for_job, set_graph_context


def _curve(curve: dict) -> dict[str, float]:
    return {str(k): float(v) for k, v in curve.items()}


def _load_allocation(path: Path) -> np.ndarray | None:
    if path.is_file():
        return np.load(path)
    ckpt = path.with_name("checkpoint.pt")
    if ckpt.is_file():
        import torch

        payload = torch.load(ckpt, map_location="cpu")
        for key in ("best_S", "S", "allocation"):
            if key in payload:
                return np.asarray(payload[key], dtype=np.float64)
    return None


def run_eval_stored(
    manifest_path: Path,
    project_root: Path,
    results_root: Path,
    *,
    stored_root: Path | None = None,
    data_dir: Path | None = None,
    only: list[str] | None = None,
    skip_existing: bool = False,
    k_eval: int | None = None,
    dry_run: bool = False,
    verbose: bool = True,
) -> None:
    from tangco.engine.baseline_sweep import load_manifest, load_seed_for_realization, p_grid_from_manifest
    from tangco.engine.baselines import baseline_allocations
    from tangco.engine.eval_methods import evaluate_all_methods
    from tangco.engine.gnn_sweep import (
        expand_gnn_jobs,
        job_matches_only,
        load_graph_for_job,
        load_seed_for_job,
        parse_gnn_only_filter,
    )
    from tangco.engine.graphs import sample_loads

    manifest = load_manifest(manifest_path)
    apply_patches(manifest.get("condition", {}).get("redistribution", "equal"))
    jobs = expand_gnn_jobs(manifest, project_root)
    if only:
        jobs = [j for j in jobs if job_matches_only(j, parse_gnn_only_filter(only))]

    graphs: list[Any] = []
    seen: set[str] = set()
    for job in jobs:
        key = graph_id_for_job(job)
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
    attack_seed = int(eval_cfg.get("attack_seed", 999))
    k_eval = int(k_eval if k_eval is not None else eval_cfg.get("k_eval", 100))

    if verbose:
        print(f"Manifest: {manifest_path}")
        print(f"Stored allocations: {stored_root}")
        print(f"Results: {results_root}")
        print(f"Graphs: {len(graphs)}")

    for i, job in enumerate(graphs, start=1):
        gid = graph_id_for_job(job)
        out_path = results_root / gid / "result.json"
        if skip_existing and out_path.exists():
            if verbose:
                print(f"[{i}/{len(graphs)}] SKIP {gid}")
            continue
        if verbose:
            print(f"[{i}/{len(graphs)}] EVAL {gid}")
        if dry_run:
            continue

        neighbors, n, edges = load_graph_for_job(job, project_root, data_dir)
        set_graph_context(neighbors, gid)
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
                S = _load_allocation(alloc_path)
                if S is None:
                    try:
                        missing.append(str(alloc_path.relative_to(project_root)))
                    except ValueError:
                        missing.append(str(alloc_path))
                    continue
                if S.shape[0] != n:
                    raise ValueError(f"{alloc_path} has length {S.shape[0]}, graph has {n}")
                methods[f"learned_gnn_{anchor}_s{seed:02d}"] = S

        if verbose and missing:
            print(f"  missing {len(missing)} stored allocations (baselines still scored)")

        results = evaluate_all_methods(
            neighbors,
            l0,
            budget,
            methods,
            p_grid_eval=p_grid,
            K_eval=k_eval,
            seed=attack_seed,
            record_cascade_stats=True,
            verbose=not verbose,
            show_progress=verbose,
            progress_desc=gid,
        )
        out = {}
        for name, res in results.items():
            out[name] = {
                "auc": float(res["auc"]),
                "p_star": float(res["p_star"]) if res["p_star"] is not None else None,
                "curve": _curve(res["curve"]),
                "mean_rounds": _curve(res.get("mean_rounds", {})),
                "mean_late_frac": _curve(res.get("mean_late_frac", {})),
            }
        meta = {
            "graph_id": gid,
            "family": job.family,
            "realization_id": job.realization_id,
            "hostname": socket.gethostname(),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "condition": condition,
            "load_seed": load_seed,
            "attack_seed": attack_seed,
            "k_eval": k_eval,
            "n_nodes": n,
            "n_edges": len(edges),
            "stored_root": str(stored_root),
            "n_methods": len(out),
            "missing_allocations": missing,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2) + "\n")
        (out_path.parent / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        if verbose:
            best = max(out.items(), key=lambda kv: kv[1]["auc"])
            print(f"  best={best[0]} AUC={best[1]['auc']:.4f}")
