"""Score one Global TANGCOpre checkpoint on the paper evaluation grid.

Three loads (uniform, Pareto, bimodal) and three budgets (0.5, 0.75, 1.0).
Targets are the five real networks and synthetic test realizations 9 and 10
of the five families. The grid is the 101-point protocol, 100 failure sets,
attack seed 999. Synthetic load seeds are 1000 + realization. Real load seeds
are the paper's. The four heuristics are scored on the same failure sets.

    python experiments/rq2_transferability/eval_grid.py --anchor uniform --seed 1

Writes results/grid/<anchor>_seed<seed>/<load>_B<budget>/<target>.json

Options (defaults reproduce the rebuttal grid):
  --realizations 1     synthetic realizations to score (default 9 10); r01 is
                       the cell set of the parametric-rule sweep.
  --checkpoint PATH    score this file instead of <results_root>/<anchor>_seed<seed>/checkpoint.pt
                       (e.g. a training snapshot); --out-tag NAME then writes to
                       grid/<anchor>_seed<seed>_<NAME>/.
"""

import argparse
import json
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
for path in (PROJECT_ROOT, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from tangco.engine.allocation import make_base_logits
from tangco.engine.baseline_sweep import p_grid_from_manifest
from tangco.engine.baselines import baseline_allocations
from tangco.engine.cascade import _simulate_cascade_csr
from tangco.engine.csr import neighbors_to_csr
from tangco.engine.eval_methods import evaluate_all_methods
from tangco.engine.graphs import compute_node_features, load_edgelist_graph, sample_loads
from tangco.engine.synthetic_graphs import discover_graph_jobs

from context import compute_context, node_degrees
from eval_to_real import load_policy, load_real_graph
from online_train import allocate_from_policy
from policy import build_graph_wiring

LOADS = ("uniform", "pareto", "bimodal")
BUDGETS = (0.5, 0.75, 1.0)
FAMILIES = (
    "er",
    "powerlaw_cm",
    "clustered_powerlaw_cm",
    "core_periphery_dcsbm",
    "random_geometric",
)
REALIZATIONS = (9, 10)
FAMILY_GLOBS = {"clustered_powerlaw_cm": "*Ctarget0p15*realization_{id:02d}.edgelist"}
HEURISTICS = ("uniform", "degree", "load", "lrfsa")


def budget_tag(budget_ratio):
    return f"B{int(round(100 * budget_ratio)):03d}"


def score_graph(policy, neighbors, *, load_dist, load_seed, budget_ratio, anchor,
                eval_cfg, extended_features, device):
    """One forward pass plus the four heuristics, on the shared failure sets."""
    n = len(neighbors)
    L0 = sample_loads(n, dist=load_dist, mean=float(eval_cfg["load_mean"]), seed=load_seed)
    budget_B = float(budget_ratio) * float(L0.sum())
    baselines = baseline_allocations(neighbors, L0, budget_B)
    x = torch.from_numpy(compute_node_features(neighbors, L0, extended=extended_features)).to(device)
    src, dst, inv_deg = build_graph_wiring(neighbors)
    context = torch.from_numpy(compute_context(L0, node_degrees(neighbors), budget_B)).to(device)
    learned = allocate_from_policy(
        policy, x, src.to(device), dst.to(device), inv_deg.to(device),
        make_base_logits(baselines[anchor], budget_B, 1.0, device), budget_B,
        context=context, tau=1.0, sigma=0.0, device=str(device),
    )
    methods = {name: baselines[name] for name in HEURISTICS}
    methods["learned_gnn"] = learned
    results = evaluate_all_methods(
        neighbors, L0, budget_B, methods,
        p_grid_eval=p_grid_from_manifest(eval_cfg),
        K_eval=int(eval_cfg["k_eval"]),
        seed=int(eval_cfg["attack_seed"]),
        record_cascade_stats=False,
        verbose=False,
    )
    return {
        name: {
            "auc": float(res["auc"]),
            "p_star": None if res["p_star"] is None else float(res["p_star"]),
        }
        for name, res in results.items()
    }


def warm(neighbors):
    indptr, indices = neighbors_to_csr(neighbors)
    n = len(neighbors)
    _simulate_cascade_csr(indptr, indices, np.ones(n), np.zeros(n), np.zeros(n, dtype=np.bool_))


def write_cell(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--anchor", required=True, choices=["uniform", "lrfsa"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--realizations", type=int, nargs="+", default=list(REALIZATIONS))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--out-tag", default=None)
    parser.add_argument("--only", nargs="+", help="Network IDs, e.g. er_r09")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text())
    eval_cfg = cfg["eval"]
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    if args.out_tag is None and eval_cfg["attack_seed"] == 20261004:
        args.out_tag = "sel"
    run_name = f"{args.anchor}_seed{args.seed}" + (f"_{args.out_tag}" if args.out_tag else "")
    results_root = PROJECT_ROOT / cfg["results_root"] / "grid" / run_name
    checkpoint_path = args.checkpoint or (PROJECT_ROOT / "checkpoints/global" / f"{args.anchor}_seed{args.seed}" / "checkpoint.pt")
    policy, ckpt = load_policy(checkpoint_path, device)
    extended = bool(cfg["training"]["extended_features"])
    print(
        f"{args.anchor} seed {args.seed}: checkpoint iter {ckpt['iter']}, "
        f"best val Δ={ckpt['best_val_score']:.5f}, device={device}",
        flush=True,
    )

    graphs = []
    for spec in eval_cfg["real_world"]:
        if args.only and spec["family"] not in args.only:
            continue
        neighbors, n, n_edges = load_real_graph(spec)
        graphs.append(dict(
            target=spec["family"], family=spec["family"], realization=None,
            neighbors=neighbors, n=n, n_edges=n_edges,
            load_seed=int(eval_cfg["real_world_load_seeds"][spec["family"]]),
        ))
    synth_root = PROJECT_ROOT / "data/synthetic/common_config"
    for job in discover_graph_jobs(synth_root, list(FAMILIES), list(args.realizations), family_globs=FAMILY_GLOBS):
        if args.only and f"{job.family}_r{job.realization_id:02d}" not in args.only:
            continue
        neighbors, n, edges = load_edgelist_graph(job.edgelist_path)
        graphs.append(dict(
            target=f"{job.family}_r{job.realization_id:02d}",
            family=job.family, realization=job.realization_id,
            neighbors=neighbors, n=n, n_edges=len(edges),
            load_seed=1000 + int(job.realization_id),
        ))

    if args.only and set(args.only) != {g["target"] for g in graphs}:
        parser.error("Target outside evaluation grid")
    for graph in graphs:
        warm(graph["neighbors"])
        for load_dist in LOADS:
            for budget_ratio in BUDGETS:
                tag = budget_tag(budget_ratio)
                out = results_root / f"{load_dist}_{tag}" / f"{graph['target']}.json"
                if args.skip_existing and out.exists():
                    print(f"  SKIP {graph['target']} {load_dist} {tag}", flush=True)
                    continue
                t0 = time.perf_counter()
                scores = score_graph(
                    policy, graph["neighbors"], load_dist=load_dist, load_seed=graph["load_seed"],
                    budget_ratio=budget_ratio, anchor=args.anchor, eval_cfg=eval_cfg,
                    extended_features=extended, device=device,
                )
                seconds = time.perf_counter() - t0
                heur = max(scores[name]["auc"] for name in HEURISTICS)
                payload = dict(
                    experiment="global_tangcopre_grid",
                    anchor=args.anchor,
                    train_seed=args.seed,
                    target=graph["target"],
                    family=graph["family"],
                    realization=graph["realization"],
                    n_nodes=graph["n"],
                    n_edges=graph["n_edges"],
                    load_dist=load_dist,
                    load_seed=graph["load_seed"],
                    budget_ratio=budget_ratio,
                    scores=scores,
                    learned_auc=scores["learned_gnn"]["auc"],
                    best_heuristic_auc=heur,
                    hostname=socket.gethostname(),
                    finished_at=datetime.now(timezone.utc).isoformat(),
                    eval_seconds=seconds,
                )
                write_cell(out, payload)
                print(
                    f"  {graph['target']:>28s} {load_dist:>8s} {tag}: "
                    f"learned {scores['learned_gnn']['auc']:.4f}  heur* {heur:.4f}  ({seconds:.0f}s)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
