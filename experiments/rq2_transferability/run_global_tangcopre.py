"""Train one Global TANGCOpre job (one anchor, one seed) from config.json.

    python experiments/rq2_transferability/run_global_tangcopre.py --anchor lrfsa --seed 0

Writes to <results_root>/<anchor>_seed<seed>/:
    checkpoint.pt       rewritten every checkpoint_every iterations (holds the full log)
    train_metrics.csv   per-iteration log, written when training ends
    run_meta.json       host, timing, settings, best validation numbers
"""

import argparse
import json
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
for path in (PROJECT_ROOT, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from tangco.engine.cascade import _simulate_cascade_csr
from tangco.engine.csr import neighbors_to_csr
from tangco.engine.gnn_sweep import cuda_device_name
from tangco.engine.graphs import load_edgelist_graph
from tangco.engine.multi_family_transfer_sweep import _load_curated_inventory

from online_train import train_global_tangcopre, write_train_metrics_csv


def load_graphs(manifest, root):
    graphs = []
    for entry in _load_curated_inventory(PROJECT_ROOT, manifest, root):
        neighbors, _, _ = load_edgelist_graph(entry["edgelist_path"])
        graphs.append(dict(graph_id=entry["graph_id"], neighbors=neighbors))
    return graphs


def warm_up_cascade_kernel(neighbors):
    """Compile the numba cascade once so the first iteration's timing is honest."""
    indptr, indices = neighbors_to_csr(neighbors)
    n = len(neighbors)
    _simulate_cascade_csr(indptr, indices, np.ones(n), np.zeros(n), np.zeros(n, dtype=np.bool_))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--anchor", required=True, choices=["uniform", "lrfsa"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--iters", type=int, help="override config iters (for smoke tests)")
    parser.add_argument("--device", help="override config device")
    parser.add_argument("--results-root", type=Path, help="override config results_root")
    parser.add_argument("--force", action="store_true", help="rerun even if run_meta.json exists")
    parser.add_argument("--progress", action="store_true", help="tqdm bar instead of periodic prints")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text())
    training, sampling, graphs_cfg = cfg["training"], cfg["sampling"], cfg["graphs"]
    if args.iters is not None:
        training["iters"] = args.iters
    if args.device is not None:
        training["device"] = args.device

    results_root = args.results_root or PROJECT_ROOT / cfg["results_root"]
    out_dir = results_root / f"{args.anchor}_seed{args.seed}"
    if (out_dir / "run_meta.json").exists() and not args.force:
        print(f"{out_dir} already finished; use --force to rerun.")
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Global TANGCOpre | anchor={args.anchor} seed={args.seed} | host={socket.gethostname()}")
    train_graphs = load_graphs(graphs_cfg["train_manifest"], graphs_cfg["train_root"])
    val_graphs = load_graphs(graphs_cfg["val_manifest"], graphs_cfg["val_root"])
    print(f"  {len(train_graphs)} train graphs, {len(val_graphs)} validation graphs")
    warm_up_cascade_kernel(train_graphs[0]["neighbors"])

    t0 = time.perf_counter()
    _, logs, _ = train_global_tangcopre(
        train_graphs,
        val_graphs,
        args.anchor,
        load_dists=sampling["load_dists"],
        load_param_ranges={d: tuple(r) for d, r in sampling["load_param_ranges"].items()},
        budget_ratio_range=tuple(sampling["budget_ratio_range"]),
        load_mean=sampling["load_mean"],
        K_train=training["k_train"],
        K_val=training["k_val"],
        train_seed=args.seed,
        val_seed=training["val_seed"],
        iters=training["iters"],
        batch_size=training["batch_size"],
        hidden=training["hidden"],
        mp_layers=training["mp_layers"],
        context_hidden=training["context_hidden"],
        lr=training["lr"],
        sigma_start=training["sigma_start"],
        sigma_end=training["sigma_end"],
        lambda_delta=training["lambda_delta"],
        device=training["device"],
        val_every=training["val_every"],
        early_stop_patience=training["early_stop_patience"],
        extended_features=training["extended_features"],
        max_draws=training["max_draws"],
        checkpoint_path=str(out_dir / "checkpoint.pt"),
        checkpoint_every=training["checkpoint_every"],
        verbose=not args.progress,
        show_progress=args.progress,
        progress_desc=f"{args.anchor} seed{args.seed}",
        # Noise controls; absent keys keep the rebuttal recipe.
        tasks_per_step=training.get("tasks_per_step", 1),
        adv_norm=training.get("adv_norm", False),
        lr_schedule=training.get("lr_schedule", "constant"),
        lr_min=training.get("lr_min", 1e-4),
        grad_clip=training.get("grad_clip", 0.0),
        ema_decay=training.get("ema_decay", 0.0),
        snapshot_every=training.get("snapshot_every", 0),
    )
    train_seconds = time.perf_counter() - t0
    write_train_metrics_csv(out_dir / "train_metrics.csv", logs)

    meta = dict(
        experiment=cfg["experiment"],
        anchor=args.anchor,
        train_seed=args.seed,
        hostname=socket.gethostname(),
        cuda_device=cuda_device_name(),
        finished_at=datetime.now(timezone.utc).isoformat(),
        train_seconds=train_seconds,
        final_iter=logs[-1]["iter"] if logs else None,
        best_val_auc=logs[-1]["val_auc_best"] if logs else None,
        best_val_delta=logs[-1]["val_delta_best"] if logs else None,
        total_rejected_draws=int(sum(row["rejected"] for row in logs)),
        graphs=graphs_cfg,
        sampling=sampling,
        training=training,
    )
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"  Done in {train_seconds / 3600:.2f} h | best val Δ={meta['best_val_delta']:.5f} | {out_dir}")


if __name__ == "__main__":
    main()
