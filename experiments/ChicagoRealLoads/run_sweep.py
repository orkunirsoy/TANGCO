#!/usr/bin/env python3
"""Instance TANGCO on Chicago with TNTP throughput as the load.

The manifest's ``load_dist`` is ``tntp_chicago_exact``: each node gets
its own equilibrium throughput. Redistribution is the paper's equal split.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from patches import apply_patches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--results-root", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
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

    apply_patches()

    manifest_path = args.manifest if args.manifest.is_absolute() else (args.project_root / args.manifest)
    project_root = args.project_root.resolve()
    results_root = args.results_root
    if results_root is None:
        results_root = HERE / "results" / "gnn" / manifest_path.stem
    if not results_root.is_absolute():
        results_root = project_root / results_root

    from tangco.engine.gnn_sweep import run_manifest

    training_overrides = {
        key: value
        for key, value in {
            "iters": args.iters,
            "k_train": args.k_train,
            "k_eval": args.k_eval,
            "batch_size": args.batch_size,
            "device": args.device,
        }.items()
        if value is not None
    }
    print(f"Chicago throughput loads from {manifest_path.name}")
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
