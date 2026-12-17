#!/usr/bin/env python3
"""Instance TANGCO under max-load initial failures.

All outputs stay under experiments/MaxLoad/. The patch is applied before
tangco.engine builds attack masks or the training band.
"""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from patches import apply_patches

torch.set_num_threads(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["gnn", "eval-stored"], required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--results-root", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--stored-root", type=Path, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--only", nargs="+", default=None)
    parser.add_argument("--anchors", nargs="+", choices=["uniform", "lrfsa"], default=None)
    parser.add_argument("--train-seeds", nargs="+", type=int, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    manifest_path = args.manifest if args.manifest.is_absolute() else project_root / args.manifest
    if args.results_root is None:
        kind = "gnn" if args.mode == "gnn" else "eval_stored"
        results_root = HERE / "results" / kind
    else:
        results_root = args.results_root if args.results_root.is_absolute() else project_root / args.results_root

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
            dry_run=args.dry_run,
            verbose=not args.quiet,
        )
        return

    apply_patches()
    from tangco.engine.gnn_sweep import run_manifest

    training_overrides = {
        k: v
        for k, v in {"iters": args.iters, "device": args.device}.items()
        if v is not None
    }
    print("Patched attacks: max-load, one mask per failure fraction")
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
