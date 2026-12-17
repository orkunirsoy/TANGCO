#!/usr/bin/env python3
"""
Run GNN or no-GNN REINFORCE training from a manifest.

Examples:
    python scripts/run_gnn_sweep.py --manifest configs/gnn_smoke.json --dry-run
    python scripts/run_gnn_sweep.py --manifest configs/gnn_smoke.json --only er:01:lrfsa
    python scripts/run_gnn_sweep.py --manifest configs/nognn_smoke.json --only er:01:lrfsa
    python scripts/run_gnn_sweep.py --manifest configs/gnn_uniform_B05.json --skip-existing
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tangco.engine.gnn_sweep import run_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="JSON or YAML manifest (see configs/gnn_smoke.json)",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root (default: parent of scripts/)",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=None,
        help="Output directory (default: results/<manifest_stem>/)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Real-world graph directory (default: <project-root>/data)",
    )
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Subset of jobs: er:01, er:01:lrfsa, us_power:uniform, ...",
    )
    parser.add_argument(
        "--anchors",
        nargs="+",
        choices=["uniform", "lrfsa"],
        default=None,
        help="Run only these anchors (for 18-way cluster sharding: 9 conditions x 2 anchors)",
    )
    parser.add_argument(
        "--train-seeds",
        nargs="+",
        type=int,
        default=None,
        help="Run only these train seeds (for cluster seed-sharding)",
    )
    parser.add_argument("--iters", type=int, default=None, help="Override manifest training.iters")
    parser.add_argument("--k-train", type=int, default=None, help="Override manifest training.k_train")
    parser.add_argument("--k-eval", type=int, default=None, help="Override manifest eval.k_eval")
    parser.add_argument("--batch-size", type=int, default=None, help="Override manifest training.batch_size")
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default=None,
        help="Override manifest training.device (cuda falls back to cpu if unavailable)",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    results_root = args.results_root
    if results_root is None:
        results_root = args.project_root / "results" / args.manifest.stem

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
        args.manifest,
        args.project_root,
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
