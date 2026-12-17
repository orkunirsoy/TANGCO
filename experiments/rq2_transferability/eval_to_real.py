"""Evaluate a Global TANGCOpre checkpoint on the paper's real networks.

Built from ``tangco.engine/multi_family_to_real_eval.py``. Same loads (per-network
seeds), anchors, single deterministic forward pass, and evaluation protocol
(101 p points over [0, 0.5], 100 attacks, attack seed 999). What changed: the
policy is the FiLM policy rebuilt from the checkpoint's ``model_config``, it
receives the network's 16-number context, and one checkpoint is evaluated
under every load in ``config.json["eval"]["load_dists"]``.

    python experiments/rq2_transferability/eval_to_real.py --anchor lrfsa --seed 0

Reads   <results_root>/<anchor>_seed<seed>/checkpoint.pt (best validation weights)
Writes  <results_root>/to_real/<load>_B075/<network>/<anchor>_seed<seed>/
        result.json (same schema as the published runs), run_meta.json, best_S.npy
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
from tangco.engine.baseline_sweep import curve_to_serialisable, p_grid_from_manifest
from tangco.engine.baselines import baseline_allocations
from tangco.engine.cascade import _simulate_cascade_csr
from tangco.engine.csr import neighbors_to_csr
from tangco.engine.eval_methods import evaluate_all_methods
from tangco.engine.gnn_sweep import cuda_device_name, load_graph_for_job
from tangco.engine.graphs import compute_node_features, sample_loads

from context import compute_context, node_degrees
from online_train import allocate_from_policy
from policy import MessagePassingPolicy, build_graph_wiring


def load_policy(checkpoint_path, device):
    """FiLM policy with the checkpoint's best validation weights."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg = ckpt["model_config"]
    policy = MessagePassingPolicy(
        in_dim=cfg["in_dim"], hidden=cfg["hidden"], layers=cfg["mp_layers"],
        context_dim=cfg["context_dim"], context_hidden=cfg["context_hidden"],
    ).to(device)
    policy.load_state_dict(ckpt["best_policy_state"])
    policy.eval()
    return policy, ckpt


def load_real_graph(spec):
    class _Job:
        is_real_world = True
        graph_type = spec["graph_type"]
        graph_path = PROJECT_ROOT / spec["path"]
        job_key = spec["family"]

    neighbors, n, edges = load_graph_for_job(_Job(), PROJECT_ROOT, PROJECT_ROOT / "data")
    return neighbors, n, len(edges)


def evaluate_network(policy, neighbors, *, load_dist, load_seed, anchor, eval_cfg,
                     extended_features, device):
    """Paper loads and budget on one network; returns the evaluation cell and the allocation."""
    n = len(neighbors)
    L0 = sample_loads(n, dist=load_dist, mean=float(eval_cfg["load_mean"]), seed=load_seed)
    budget_B = float(eval_cfg["budget_ratio"]) * float(L0.sum())
    S_base = baseline_allocations(neighbors, L0, budget_B)[anchor]

    x = torch.from_numpy(compute_node_features(neighbors, L0, extended=extended_features)).to(device)
    src, dst, inv_deg = build_graph_wiring(neighbors)
    context = torch.from_numpy(compute_context(L0, node_degrees(neighbors), budget_B)).to(device)
    S = allocate_from_policy(
        policy, x, src.to(device), dst.to(device), inv_deg.to(device),
        make_base_logits(S_base, budget_B, 1.0, device), budget_B,
        context=context, tau=1.0, sigma=0.0, device=str(device),
    )

    results = evaluate_all_methods(
        neighbors, L0, budget_B, {"learned_gnn": S},
        p_grid_eval=p_grid_from_manifest(eval_cfg), K_eval=int(eval_cfg["k_eval"]),
        seed=int(eval_cfg["attack_seed"]), record_cascade_stats=False, verbose=False,
    )
    cell = {
        method: dict(
            auc=float(res["auc"]),
            p_star=None if res["p_star"] is None else float(res["p_star"]),
            curve=curve_to_serialisable(res["curve"]),
        )
        for method, res in results.items()
    }
    return cell, S


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--anchor", required=True, choices=["uniform", "lrfsa"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--results-root", type=Path, help="override config results_root")
    parser.add_argument("--targets", nargs="+", help="subset of network families")
    parser.add_argument("--loads", nargs="+", help="subset of load distributions")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text())
    eval_cfg = cfg["eval"]
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    results_root = args.results_root or PROJECT_ROOT / cfg["results_root"]
    run_name = f"{args.anchor}_seed{args.seed}"
    checkpoint_path = results_root / run_name / "checkpoint.pt"
    policy, ckpt = load_policy(checkpoint_path, device)
    extended_features = bool(cfg["training"]["extended_features"])
    budget_tag = f"B{int(round(100 * eval_cfg['budget_ratio'])):03d}"
    print(f"{run_name}: checkpoint iter {ckpt['iter']}, best val Δ={ckpt['best_val_score']:.5f}")

    specs = [s for s in eval_cfg["real_world"] if not args.targets or s["family"] in args.targets]
    loads = [d for d in eval_cfg["load_dists"] if not args.loads or d in args.loads]
    for spec in specs:
        neighbors, n, n_edges = load_real_graph(spec)
        indptr, indices = neighbors_to_csr(neighbors)
        _simulate_cascade_csr(indptr, indices, np.ones(n), np.zeros(n), np.zeros(n, dtype=np.bool_))
        load_seed = int(eval_cfg["real_world_load_seeds"][spec["family"]])

        for load_dist in loads:
            out_dir = results_root / "to_real" / f"{load_dist}_{budget_tag}" / spec["family"] / run_name
            if args.skip_existing and (out_dir / "result.json").exists():
                print(f"  SKIP {spec['family']} {load_dist} (exists)")
                continue
            out_dir.mkdir(parents=True, exist_ok=True)

            t0 = time.perf_counter()
            cell, S = evaluate_network(
                policy, neighbors, load_dist=load_dist, load_seed=load_seed, anchor=args.anchor,
                eval_cfg=eval_cfg, extended_features=extended_features, device=device,
            )
            seconds = time.perf_counter() - t0
            auc = cell["learned_gnn"]["auc"]

            np.save(out_dir / "best_S.npy", S)
            result = dict(
                experiment="global_tangcopre_to_real",
                source_family="mixed",
                target_family=spec["family"],
                test=cell,
                test_mean_auc=auc,
                learned_gnn_auc=auc,
            )
            meta = dict(
                experiment="global_tangcopre_to_real",
                anchor=args.anchor,
                train_seed=args.seed,
                source_checkpoint=str(checkpoint_path),
                checkpoint_iter=ckpt["iter"],
                target_family=spec["family"],
                graph_type=spec["graph_type"],
                graph_path=spec["path"],
                n_nodes=n,
                n_edges=n_edges,
                load_dist=load_dist,
                load_seed=load_seed,
                budget_ratio=eval_cfg["budget_ratio"],
                eval=dict((k, v) for k, v in eval_cfg.items() if k not in ("real_world", "real_world_load_seeds")),
                hostname=socket.gethostname(),
                device=str(device),
                cuda_device=cuda_device_name(),
                finished_at=datetime.now(timezone.utc).isoformat(),
                eval_seconds=seconds,
            )
            (out_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
            (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
            print(f"  {spec['family']:>18s} {load_dist:>7s}: AUC={auc:.4f}  ({seconds:.0f}s)")


if __name__ == "__main__":
    main()
