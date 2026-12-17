#!/usr/bin/env python3
"""Train or evaluate under a cascade-robustness manifest.

Examples
--------
    python experiments/CascadeRobustness/run_sweep.py --mode gnn \\
        --manifest experiments/CascadeRobustness/configs/unif_degree_B075.json \\
        --anchors uniform --skip-existing

    python experiments/CascadeRobustness/run_sweep.py --mode cache \\
        --manifest experiments/CascadeRobustness/configs/betw_equal_B075.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from patches import apply_patches, graph_id_for_job, set_graph_context
from loads import betweenness_loads


def load_manifest(path: Path) -> dict:
    with path.open() as fh:
        return json.load(fh)


def configure_from_manifest(manifest: dict) -> int:
    condition = manifest.get("condition", {})
    return apply_patches(condition.get("redistribution", "equal"))


def default_results_root(mode: str, manifest: Path) -> Path:
    return HERE / "results" / mode / manifest.stem


def run_cache(manifest_path: Path, project_root: Path, data_dir: Path | None, only: list[str] | None) -> None:
    from tangco.engine.gnn_sweep import expand_gnn_jobs, job_matches_only, load_graph_for_job, parse_gnn_only_filter

    manifest = load_manifest(manifest_path)
    jobs = expand_gnn_jobs(manifest, project_root)
    seen: set[str] = set()
    unique = []
    for job in jobs:
        key = graph_id_for_job(job)
        if key in seen:
            continue
        seen.add(key)
        unique.append(job)
    if only:
        specs = parse_gnn_only_filter(only)
        unique = [j for j in unique if job_matches_only(j, specs)]

    if data_dir is None:
        data_dir = project_root / "data"
    mean = float(manifest["condition"].get("load_mean", 250.0))
    print(f"Building betweenness cache for {len(unique)} graphs (mean={mean})")
    for job in unique:
        gid = graph_id_for_job(job)
        print(f"  {gid} ...", flush=True)
        neighbors, n, _ = load_graph_for_job(job, project_root, data_dir)
        set_graph_context(neighbors, gid)
        loads = betweenness_loads(neighbors, mean=mean, graph_id=gid)
        print(f"    N={n}  min={loads.min():.2f}  mean={loads.mean():.2f}  max={loads.max():.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["gnn", "baseline", "eval-stored", "cache"], required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--results-root", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--stored-root", type=Path, default=None, help="Existing K=3 allocations for eval-stored")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--only", nargs="+", default=None)
    parser.add_argument("--anchors", nargs="+", choices=["uniform", "lrfsa"], default=None)
    parser.add_argument("--train-seeds", nargs="+", type=int, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--k-train", type=int, default=None)
    parser.add_argument("--k-eval", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    manifest_path = args.manifest if args.manifest.is_absolute() else PROJECT_ROOT / args.manifest
    project_root = args.project_root.resolve()
    results_root = args.results_root
    if results_root is None:
        results_root = default_results_root("gnn" if args.mode == "gnn" else args.mode.replace("-", "_"), manifest_path)
    if not results_root.is_absolute():
        results_root = PROJECT_ROOT / results_root

    if args.mode == "cache":
        run_cache(manifest_path, project_root, args.data_dir, args.only)
        return

    if args.mode == "eval-stored":
        from eval_stored import run_eval_stored

        run_eval_stored(
            manifest_path,
            project_root,
            results_root,
            stored_root=args.stored_root,
            data_dir=args.data_dir,
            only=args.only,
            skip_existing=args.skip_existing,
            k_eval=args.k_eval,
            dry_run=args.dry_run,
            verbose=not args.quiet,
        )
        return

    manifest = load_manifest(manifest_path)
    mode = configure_from_manifest(manifest)
    print(f"Patched cascade redistribution={manifest['condition'].get('redistribution', 'equal')} (mode={mode})")
    print(f"Load dist={manifest['condition'].get('load_dist')}")

    if args.mode == "baseline":
        from tangco.engine.baseline_sweep import run_manifest

        run_manifest(
            manifest_path,
            project_root,
            results_root,
            skip_existing=args.skip_existing,
            only=args.only,
            k_eval_override=args.k_eval,
            dry_run=args.dry_run,
            verbose=not args.quiet,
        )
        return

    from tangco.engine.gnn_sweep import run_manifest

    training_overrides = {
        k: v
        for k, v in {
            "iters": args.iters,
            "k_train": args.k_train,
            "k_eval": args.k_eval,
            "batch_size": args.batch_size,
            "device": args.device,
        }.items()
        if v is not None
    }
    run_manifest(
        manifest_path,
        project_root,
        results_root,
        skip_existing=args.skip_existing,
        only=args.only,
        anchors_filter=args.anchors,
        train_seeds_filter=args.train_seeds,
        data_dir=args.data_dir,
        training_overrides=training_overrides or None,
        dry_run=args.dry_run,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
