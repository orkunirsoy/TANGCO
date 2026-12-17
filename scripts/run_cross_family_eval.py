#!/usr/bin/env python3
"""
Eval-only cross-family transfer: apply E3 within-family checkpoints to other families' test graphs.

Examples:
    python scripts/run_cross_family_eval.py --manifest configs/transfer_uniform_B075.json --dry-run
    python scripts/run_cross_family_eval.py --manifest configs/transfer_uniform_B075.json \\
        --source er --target powerlaw_cm --anchors lrfsa --train-seeds 0
    python scripts/run_cross_family_eval.py --manifest configs/transfer_uniform_B075.json --skip-existing
    python scripts/run_cross_family_eval.py --manifest configs/transfer_pareto_B075.json --skip-existing
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tangco.engine.cross_family_eval import run_cross_family_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="JSON manifest (reuse configs/transfer_{uniform|pareto}_B075.json)",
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
        help="Output directory (default: results/gnn_phase1/transfer/cross_family/<manifest_stem>/)",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=None,
        help="E3 within-family results root (default: results/gnn_phase1/transfer/within_family/<manifest_stem>/)",
    )
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--source",
        nargs="+",
        default=None,
        help="Restrict source families (e.g. er powerlaw_cm)",
    )
    parser.add_argument(
        "--target",
        nargs="+",
        default=None,
        help="Restrict target families",
    )
    parser.add_argument(
        "--anchors",
        nargs="+",
        choices=["uniform", "lrfsa"],
        default=None,
        help="Run only these anchors",
    )
    parser.add_argument(
        "--train-seeds",
        nargs="+",
        type=int,
        default=None,
        help="Run only these train seeds (e.g. 0 1)",
    )
    parser.add_argument("--k-eval", type=int, default=None, help="Override eval.k_eval")
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default=None,
        help="Override device (cuda falls back to cpu if unavailable)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel process workers for eval-only jobs (default: 1)",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    within_default = (
        args.project_root
        / "results"
        / "gnn_phase1"
        / "transfer"
        / "within_family"
        / args.manifest.stem
    )
    results_root = args.results_root or (
        args.project_root
        / "results"
        / "gnn_phase1"
        / "transfer"
        / "cross_family"
        / args.manifest.stem
    )
    source_root = args.source_root or within_default

    run_cross_family_manifest(
        args.manifest,
        args.project_root,
        results_root,
        source_root,
        skip_existing=args.skip_existing,
        sources=args.source,
        targets=args.target,
        anchors_filter=args.anchors,
        train_seeds_filter=args.train_seeds,
        device_override=args.device,
        k_eval_override=args.k_eval,
        workers=max(1, int(args.workers)),
        dry_run=args.dry_run,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
