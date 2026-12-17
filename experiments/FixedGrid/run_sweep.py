#!/usr/bin/env python3
"""Instance TANGCO trained on a fixed p-grid instead of the anchor band.

All outputs stay under experiments/FixedGrid/. The patch is applied before
tangco.engine chooses the training grid. Evaluation stays on the paper's
101-point grid.
"""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "24")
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

from patches import FIXED_P_GRID, apply_patches

torch.set_num_threads(1)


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
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    manifest_path = args.manifest if args.manifest.is_absolute() else project_root / args.manifest
    if args.results_root is None:
        results_root = HERE / "results" / "gnn"
    else:
        results_root = args.results_root if args.results_root.is_absolute() else project_root / args.results_root

    apply_patches()
    from tangco.engine.gnn_sweep import run_manifest

    training_overrides = {
        k: v
        for k, v in {"iters": args.iters, "device": args.device}.items()
        if v is not None
    }
    lo, hi = float(FIXED_P_GRID[0]), float(FIXED_P_GRID[-1])
    print(f"Patched training grid: {len(FIXED_P_GRID)} points on [{lo:.3f}, {hi:.3f}]")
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
        verbose=True,
    )


if __name__ == "__main__":
    main()
