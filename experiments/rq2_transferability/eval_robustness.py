"""Score the global TANGCO^pre "new 10k" checkpoints on the rebuttal robustness cases.

No training. For each graph of the case: the case's own loads, the four heuristics,
and one forward pass for each of the six checkpoints (Uniform and LR-FSA anchors,
seeds 0-2), all scored on the same failure sets under the case's cascade/attack.
Scored twice: the case's reporting attack seed (999) and the selection seed 20261004
(for max-load the masks depend only on the loads, so both passes use the same masks).

Each case runs in its own process, because the case folders patch tangco.engine
in different ways (load sampler, redistribution kernel, attack sampler).

    python experiments/rq2_transferability/eval_robustness.py --case tntp

Cases (folder / manifest):
  betweenness  CascadeRobustness/configs/betw_equal_B075.json   (1.1)
  degree       CascadeRobustness/configs/unif_degree_B075.json  (1.2)
  residual     CascadeRobustness/configs/unif_residual_B075.json(1.3)
  tntp         DataDerivedLoads/configs/tntp_equal_B075.json    (1.4)
  activsg      DataDerivedLoads/configs/activsg_equal_B075.json (1.4)
  chicago075   ChicagoRealLoads/configs/chicago_tntp_B075.json  (1.6)
  chicago1     ChicagoRealLoads/configs/chicago_tntp_B1.json    (1.6)
  maxload      MaxLoad/configs/maxload_equal_B075.json          (1.7)

Writes results_pilot/new/robustness/<case>/<target>.json
"""

import argparse
import json
import os
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REBUTTALS = HERE.parent
PROJECT_ROOT = HERE.parents[1]

CASES = {
    "betweenness": ("CascadeRobustness", "betw_equal_B075.json"),
    "degree": ("CascadeRobustness", "unif_degree_B075.json"),
    "residual": ("CascadeRobustness", "unif_residual_B075.json"),
    "tntp": ("DataDerivedLoads", "tntp_equal_B075.json"),
    "activsg": ("DataDerivedLoads", "activsg_equal_B075.json"),
    "chicago075": ("ChicagoRealLoads", "chicago_tntp_B075.json"),
    "chicago1": ("ChicagoRealLoads", "chicago_tntp_B1.json"),
    "maxload": ("MaxLoad", "maxload_equal_B075.json"),
}
ANCHORS = ("uniform", "lrfsa")
SEEDS = (0, 1, 2)
SELECTION_SEED = 20261004
HEURISTICS = ("uniform", "degree", "load", "lrfsa")

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--case", required=True, choices=sorted(CASES))
parser.add_argument("--config", type=Path, default=HERE / "config_pilot_new.json")
parser.add_argument("--skip-existing", action="store_true")
parser.add_argument("--only", nargs="*", default=None, help="score only these targets (smoke test)")
parser.add_argument("--out-name", default="robustness", help="folder under results_pilot/new/")
parser.add_argument("--save-allocations", action="store_true",
                    help="also write <target>_allocations.npz with the heuristic and global allocations")
args = parser.parse_args()

folder, manifest_name = CASES[args.case]
CASE_DIR = REBUTTALS / folder
# Case folder first (patches, loads, pools, attacks, cascade_variants), then the global-model code.
for path in (PROJECT_ROOT, HERE, CASE_DIR):
    if str(path) in sys.path:
        sys.path.remove(str(path))
    sys.path.insert(0, str(path))
os.environ.setdefault("NUMBA_CACHE_DIR", str(CASE_DIR / ".numba_cache"))

manifest = json.loads((CASE_DIR / "configs" / manifest_name).read_text())
condition = manifest["condition"]

import patches  # noqa: E402  (the case folder's)

if folder == "CascadeRobustness":
    patches.apply_patches(condition.get("redistribution", "equal"))
else:
    patches.apply_patches()

import numpy as np  # noqa: E402
import torch  # noqa: E402

import tangco.engine.eval_methods as eval_methods  # noqa: E402
import tangco.engine.gnn_sweep as gnn_sweep  # noqa: E402
import tangco.engine.graphs as graphs  # noqa: E402
from tangco.engine.allocation import make_base_logits  # noqa: E402
from tangco.engine.baseline_sweep import p_grid_from_manifest  # noqa: E402
from tangco.engine.baselines import baseline_allocations  # noqa: E402

from context import compute_context, node_degrees  # noqa: E402
from eval_to_real import load_policy  # noqa: E402
from online_train import allocate_from_policy  # noqa: E402
from policy import build_graph_wiring  # noqa: E402


def main():
    import numba

    if "NUMBA_NUM_THREADS" in os.environ:
        numba.set_num_threads(int(os.environ["NUMBA_NUM_THREADS"]))
    cfg = json.loads(args.config.read_text())
    extended = bool(cfg["training"]["extended_features"])
    device = torch.device("cpu")
    ckpt_root = PROJECT_ROOT / "checkpoints/global"
    policies = {}
    for anchor in ANCHORS:
        for seed in SEEDS:
            policy, ckpt = load_policy(ckpt_root / f"{anchor}_seed{seed}" / "checkpoint.pt", device)
            policies[f"global_{anchor}_s{seed}"] = (anchor, policy)
            print(f"loaded {anchor} seed {seed}: iter {ckpt['iter']}, best val {ckpt['best_val_score']:.5f}", flush=True)

    eval_cfg = manifest["eval"]
    p_grid = p_grid_from_manifest(eval_cfg)
    k_eval = int(eval_cfg["k_eval"])
    report_seed = int(eval_cfg["attack_seed"])
    budget_ratio = float(condition["budget_ratio"])
    load_mean = float(condition.get("load_mean", 250.0))
    load_dist = condition["load_dist"]
    out_root = HERE / "results_pilot" / "new" / args.out_name / args.case

    seen, jobs = set(), []
    for job in gnn_sweep.expand_gnn_jobs(manifest, PROJECT_ROOT):
        if job.anchor == "uniform" and job.train_seed == 0 and job.graph_job_key not in seen:
            seen.add(job.graph_job_key)
            jobs.append(job)
    print(f"case {args.case}: {len(jobs)} graphs, load {load_dist}, B={budget_ratio}, "
          f"redistribution {condition.get('redistribution', 'equal')}, threads {numba.get_num_threads()}", flush=True)

    for job in jobs:
        target = job.family if job.realization_id is None else f"{job.family}_r{int(job.realization_id):02d}"
        if args.only and target not in args.only:
            continue
        out = out_root / f"{target}.json"
        if args.skip_existing and out.exists():
            print(f"  SKIP {target}", flush=True)
            continue
        t0 = time.perf_counter()
        # Module attributes, so the case patches (graph context, load sampler) apply.
        neighbors, n, n_edges = gnn_sweep.load_graph_for_job(job, PROJECT_ROOT, PROJECT_ROOT / "data")
        load_seed = gnn_sweep.load_seed_for_job(manifest, job)
        L0 = graphs.sample_loads(n, dist=load_dist, mean=load_mean, seed=load_seed)
        budget_B = budget_ratio * float(L0.sum())
        baselines = baseline_allocations(neighbors, L0, budget_B)
        x = torch.from_numpy(graphs.compute_node_features(neighbors, L0, extended=extended)).to(device)
        src, dst, inv_deg = build_graph_wiring(neighbors)
        context = torch.from_numpy(compute_context(L0, node_degrees(neighbors), budget_B)).to(device)
        methods = {name: baselines[name] for name in HEURISTICS}
        for key, (anchor, policy) in policies.items():
            methods[key] = allocate_from_policy(
                policy, x, src, dst, inv_deg,
                make_base_logits(baselines[anchor], budget_B, 1.0, device), budget_B,
                context=context, tau=1.0, sigma=0.0, device="cpu",
            )
        scores = {}
        for tag, seed in (("report", report_seed), ("selection", SELECTION_SEED)):
            res = eval_methods.evaluate_all_methods(
                neighbors, L0, budget_B, methods, p_grid_eval=p_grid, K_eval=k_eval, seed=seed,
                record_cascade_stats=False, verbose=False,
            )
            scores[tag] = {name: float(r["auc"]) for name, r in res.items()}
        seconds = time.perf_counter() - t0
        payload = dict(
            experiment="global_tangcopre_new10k_robustness", case=args.case,
            manifest=f"{folder}/configs/{manifest_name}", target=target, family=job.family,
            realization=job.realization_id, n_nodes=n,
            n_edges=n_edges if isinstance(n_edges, int) else len(n_edges), load_dist=load_dist,
            load_seed=load_seed, budget_ratio=budget_ratio,
            redistribution=condition.get("redistribution", "equal"), attack=condition.get("attack", "random"),
            report_attack_seed=report_seed, selection_attack_seed=SELECTION_SEED, k_eval=k_eval,
            scores=scores, best_heuristic_auc=max(scores["report"][h] for h in HEURISTICS),
            hostname=socket.gethostname(), finished_at=datetime.now(timezone.utc).isoformat(),
            eval_seconds=seconds,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        if args.save_allocations:
            # Heuristics and the six global allocations (sigma=0), same order as `methods`.
            np.savez_compressed(out_root / f"{target}_allocations.npz", L0=L0, budget_B=budget_B,
                                **{name: np.asarray(S, dtype=np.float64) for name, S in methods.items()})
        out.write_text(json.dumps(payload, indent=2) + "\n")
        rep = scores["report"]
        print(f"  {target:>28s}: heur* {payload['best_heuristic_auc']:.4f}  "
              + " ".join(f"{k.replace('global_', '')}={rep[k]:.4f}" for k in policies) + f"  ({seconds:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
