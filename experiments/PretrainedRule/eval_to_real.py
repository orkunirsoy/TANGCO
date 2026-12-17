"""Evaluate one pretrained additive-power anchor on the five real networks.

Three loads (uniform, Pareto, bimodal) and three budgets (0.5, 0.75, 1.0),
on the paper's 101-point grid over p in [0, 0.5] with 100 failure samples
and attack seed 999. Load seeds are the paper's real-network seeds. The four
heuristics are scored on the same failure sets. Every cell is also scored on
the selection attack seed (20261004), stored under ``selection``, so the
anchor can be chosen per cell without looking at the reporting set.

    python experiments/PretrainedRule/eval_to_real.py --anchor uniform --seed 0

Reads  <results_root>/<anchor>_seed<seed>/best_params.json
Writes <results_root>/to_real/<load>_B<budget>/<network>/<anchor>_seed<seed>/
"""

from __future__ import annotations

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
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from tangco.engine.baseline_sweep import curve_to_serialisable, p_grid_from_manifest
from tangco.engine.baselines import baseline_allocations
from tangco.engine.cascade import _simulate_cascade_csr
from tangco.engine.csr import neighbors_to_csr
from tangco.engine.eval_methods import evaluate_all_methods
from tangco.engine.gnn_sweep import load_graph_for_job
from tangco.engine.graphs import sample_loads

from rule import allocation, node_features


def load_real_graph(spec):
    class _Job:
        is_real_world = True
        graph_type = spec["graph_type"]
        graph_path = PROJECT_ROOT / spec["path"]
        job_key = spec["family"]

    neighbors, n, edges = load_graph_for_job(_Job(), PROJECT_ROOT, PROJECT_ROOT / "data")
    return neighbors, n, len(edges)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--anchor", required=True, choices=["uniform", "lrfsa"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--results-root", type=Path)
    parser.add_argument("--targets", nargs="+")
    parser.add_argument("--loads", nargs="+")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text())
    eval_cfg = cfg["eval"]
    results_root = args.results_root or PROJECT_ROOT / cfg["results_root"]
    run_name = f"{args.anchor}_seed{args.seed}"
    fitted = json.loads((results_root / run_name / "best_params.json").read_text())
    params = fitted["params"]
    print(
        f"{run_name}: best Δ {fitted['val_delta']:+.4f} at generation {fitted['generation']}",
        flush=True,
    )

    p_grid = p_grid_from_manifest(eval_cfg)
    specs = [s for s in eval_cfg["real_world"] if not args.targets or s["family"] in args.targets]
    loads = [d for d in eval_cfg["load_dists"] if not args.loads or d in args.loads]
    budgets = [float(b) for b in eval_cfg["budget_ratios"]]

    for spec in specs:
        neighbors, n, n_edges = load_real_graph(spec)
        indptr, indices = neighbors_to_csr(neighbors)
        _simulate_cascade_csr(indptr, indices, np.ones(n), np.zeros(n), np.zeros(n, dtype=np.bool_))
        load_seed = int(eval_cfg["real_world_load_seeds"][spec["family"]])

        for load_dist in loads:
            L0 = sample_loads(n, dist=load_dist, mean=float(eval_cfg["load_mean"]), seed=load_seed)
            risk, degree, load = node_features(neighbors, L0)
            for budget_ratio in budgets:
                budget_tag = f"B{int(round(100 * budget_ratio)):03d}"
                out_dir = results_root / "to_real" / f"{load_dist}_{budget_tag}" / spec["family"] / run_name
                if args.skip_existing and (out_dir / "result.json").exists():
                    print(f"  SKIP {spec['family']} {load_dist} {budget_tag}", flush=True)
                    continue
                out_dir.mkdir(parents=True, exist_ok=True)
                budget_B = budget_ratio * float(L0.sum())
                S = allocation(risk, degree, load, params, budget_B)
                methods = {**baseline_allocations(neighbors, L0, budget_B), "pretrained_rule": S}

                t0 = time.perf_counter()

                def score(attack_seed, with_curves):
                    results = evaluate_all_methods(
                        neighbors, L0, budget_B, methods, p_grid_eval=p_grid,
                        K_eval=int(eval_cfg["k_eval"]), seed=int(attack_seed),
                        record_cascade_stats=False, verbose=False,
                    )
                    out = {}
                    for method, res in results.items():
                        entry = dict(
                            auc=float(res["auc"]),
                            p_star=None if res["p_star"] is None else float(res["p_star"]),
                        )
                        if with_curves:
                            entry["curve"] = curve_to_serialisable(res["curve"])
                        out[method] = entry
                    return out

                cell = score(eval_cfg["attack_seed"], True)
                selection = score(eval_cfg["selection_seed"], False)
                seconds = time.perf_counter() - t0
                auc = cell["pretrained_rule"]["auc"]
                np.save(out_dir / "best_S.npy", S)
                result = dict(
                    experiment="pretrained_additive_power_to_real",
                    anchor=args.anchor,
                    target_family=spec["family"],
                    load_dist=load_dist,
                    budget_ratio=budget_ratio,
                    params=params,
                    test=cell,
                    selection=selection,
                    selection_seed=int(eval_cfg["selection_seed"]),
                    pretrained_rule_auc=auc,
                    pretrained_rule_selection_auc=selection["pretrained_rule"]["auc"],
                )
                meta = dict(
                    experiment="pretrained_additive_power_to_real",
                    anchor=args.anchor,
                    train_seed=args.seed,
                    best_generation=fitted["generation"],
                    best_fevals=fitted["fevals"],
                    best_val_delta=fitted["val_delta"],
                    attack_seed=int(eval_cfg["attack_seed"]),
                    target_family=spec["family"],
                    graph_type=spec["graph_type"],
                    graph_path=spec["path"],
                    n_nodes=n,
                    n_edges=n_edges,
                    load_dist=load_dist,
                    load_seed=load_seed,
                    budget_ratio=budget_ratio,
                    hostname=socket.gethostname(),
                    finished_at=datetime.now(timezone.utc).isoformat(),
                    eval_seconds=seconds,
                )
                (out_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
                (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
                heur = max(cell[name]["auc"] for name in ("uniform", "degree", "load", "lrfsa"))
                print(
                    f"  {spec['family']:>18s} {load_dist:>8s} {budget_tag}: "
                    f"rule {auc:.4f}  best heuristic {heur:.4f}  ({seconds:.0f}s)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
