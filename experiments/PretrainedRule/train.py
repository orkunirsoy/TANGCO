"""Fit the additive-power rule on the Global TANGCOpre pretraining graphs.

One CMA-ES generation is one task. Every candidate in the generation is scored
on that task's anchor band, with the same failure sets, so CMA-ES only sees
the ranking inside the generation. Validation every ``val_every`` generations
is the mean AUC gain over the anchor on the frozen validation tasks. The
incumbent is the parameter vector with the best validation gain, starting from
the exact anchor formula. The evaluation cap is 20,000 x 32 = 640,000
allocation scores, the same budget as one Global TANGCOpre anchor.

Early stopping: the run ends when the best validation gain has not improved
by more than ``early_stop_min_delta`` for ``early_stop_patience`` checks in a
row (checks every ``val_every`` generations). The search usually converges
well before the cap. ``max_std`` caps the CMA step size in the encoded space.

    python experiments/PretrainedRule/train.py --anchor uniform --seed 0

A checkpoint is written every validation. Starting the same command again
continues from that checkpoint until ``run_meta.json`` exists.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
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

from tangco.engine.cascade import _simulate_cascade_csr
from tangco.engine.csr import neighbors_to_csr
from tangco.engine.evaluation import estimate_auc
from tangco.engine.graphs import load_edgelist_graph
from tangco.engine.multi_family_transfer_sweep import _load_curated_inventory

from rule import allocation, decode, encode, initial_params, node_features
from tasks import build_validation_tasks, draw_training_task, permutation_schedule, prepare_graph


def population_size(dimension: int) -> int:
    """Default CMA-ES population, 4 + floor(3 ln d)."""
    return 4 + int(math.floor(3.0 * math.log(dimension)))


def load_graphs(manifest_rel, root_rel):
    graphs = []
    for entry in _load_curated_inventory(PROJECT_ROOT, manifest_rel, root_rel):
        neighbors, _, _ = load_edgelist_graph(entry["edgelist_path"])
        graphs.append(dict(graph_id=entry["graph_id"], neighbors=neighbors))
    return graphs


def warm_up(neighbors):
    indptr, indices = neighbors_to_csr(neighbors)
    n = len(neighbors)
    _simulate_cascade_csr(indptr, indices, np.ones(n), np.zeros(n), np.zeros(n, dtype=np.bool_))


def score_allocation(task, S) -> float:
    return float(estimate_auc(
        task["graph"]["neighbors"], task["L0"], S, task["p_grid"], attacks_by_p=task["attacks"],
    )[0])


def rule_allocation(task, params):
    risk, degree, load = node_features(task["graph"]["neighbors"], task["L0"])
    return allocation(risk, degree, load, params, task["budget_B"])


def validation_means(params, tasks):
    aucs, deltas = [], []
    for task in tasks:
        auc = score_allocation(task, rule_allocation(task, params))
        aucs.append(auc)
        deltas.append(auc - task["anchor_val_auc"])
    return float(np.mean(aucs)), float(np.mean(deltas))


def attach_anchor_auc(tasks):
    for task in tasks:
        task["anchor_val_auc"] = score_allocation(task, task["S_base"])


def write_history(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_best(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


def save_checkpoint(path: Path, es, **state) -> None:
    blob = pickle.dumps({"es": es, **state}, protocol=4)
    tmp = path.with_suffix(".pkl.tmp")
    tmp.write_bytes(blob)
    tmp.replace(path)


def load_checkpoint(path: Path) -> dict:
    with path.open("rb") as fh:
        return pickle.load(fh)


def cma_options(train_seed, max_fevals, popsize, max_std=None):
    """Run until the evaluation cap or our validation early stop. pycma's own stagnation stops are off."""
    options = {
        "seed": int(train_seed),
        "maxfevals": int(max_fevals),
        "maxiter": 10**9,
        "popsize": int(popsize),
        "verbose": -9,
        "tolflatfitness": 1e12,
        "tolfun": 0,
        "tolfunhist": 0,
        "tolx": 0,
        "tolstagnation": 0,
        "minstd": 1e-4,
    }
    if max_std is not None:
        options["maxstd"] = float(max_std)
    return options


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--anchor", required=True, choices=["uniform", "lrfsa"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--results-root", type=Path)
    parser.add_argument("--max-fevals", type=int, help="override the 640,000 allocation-score cap")
    parser.add_argument("--max-val-tasks", type=int, help="debug cap on the frozen validation set")
    parser.add_argument("--force", action="store_true", help="ignore an existing checkpoint and run_meta.json")
    args = parser.parse_args()

    import cma

    cfg = json.loads(args.config.read_text())
    training, sampling, graphs_cfg = cfg["training"], cfg["sampling"], cfg["graphs"]
    max_fevals = int(args.max_fevals if args.max_fevals is not None else training["max_fevals"])
    exponent_hi = float(training["exponent_hi"])
    popsize = population_size(6)
    results_root = args.results_root or PROJECT_ROOT / cfg["results_root"]
    out_dir = results_root / f"{args.anchor}_seed{args.seed}"
    if (out_dir / "run_meta.json").exists() and not args.force:
        print(f"{out_dir} already finished.")
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Pretrained additive power | anchor={args.anchor} seed={args.seed} | "
        f"host={socket.gethostname()} | cap={max_fevals} popsize={popsize}",
        flush=True,
    )
    train_graphs = [prepare_graph(g) for g in load_graphs(graphs_cfg["train_manifest"], graphs_cfg["train_root"])]
    val_raw = [prepare_graph(g) for g in load_graphs(graphs_cfg["val_manifest"], graphs_cfg["val_root"])]
    print(f"  {len(train_graphs)} train graphs, {len(val_raw)} validation graphs", flush=True)
    warm_up(train_graphs[0]["neighbors"])

    load_dists = tuple(sampling["load_dists"])
    load_param_ranges = {name: tuple(bounds) for name, bounds in sampling["load_param_ranges"].items()}
    budget_ratio_range = tuple(sampling["budget_ratio_range"])
    build = dict(anchor=args.anchor, load_mean=float(sampling["load_mean"]))

    print("  Building validation tasks ...", flush=True)
    t_val = time.perf_counter()
    val_tasks, val_skipped = build_validation_tasks(
        val_raw, load_dists=load_dists, load_param_ranges=load_param_ranges,
        budget_ratio_range=budget_ratio_range, val_seed=int(training["val_seed"]),
        max_tasks=args.max_val_tasks, K_attacks=int(training["k_val"]), **build,
    )
    attach_anchor_auc(val_tasks)
    anchor_mean = float(np.mean([task["anchor_val_auc"] for task in val_tasks]))
    print(
        f"  {len(val_tasks)} validation tasks, {len(val_skipped)} skipped, "
        f"mean anchor AUC {anchor_mean:.4f} ({time.perf_counter() - t_val:.0f}s)",
        flush=True,
    )

    n_generations = math.ceil(max_fevals / popsize) + 5
    schedule = permutation_schedule(len(train_graphs), n_generations, args.seed)
    start = initial_params(args.anchor)
    init_auc, init_delta = validation_means(start, val_tasks)
    print(f"  start val AUC {init_auc:.4f}  Δ {init_delta:+.4f}", flush=True)

    checkpoint_path = out_dir / "checkpoint.pkl"
    prior_seconds = 0.0
    if checkpoint_path.exists() and not args.force:
        saved = load_checkpoint(checkpoint_path)
        es = saved["es"]
        task_rng = saved["task_rng"]
        best = saved["best"]
        history = saved["history"]
        total_rejected = int(saved["total_rejected"])
        completed = int(saved["completed"])
        prior_seconds = float(saved.get("elapsed_seconds", 0.0))
        patience = int(saved.get("patience", 0))
        print(
            f"  resumed at generation {completed}, best Δ {best['val_delta']:+.4f} "
            f"at generation {best['generation']}, patience {patience}",
            flush=True,
        )
    else:
        task_rng = np.random.default_rng([int(args.seed), 1])
        best = dict(
            params=start, val_auc=init_auc, val_delta=init_delta, generation=0, fevals=0,
        )
        history = [{
            "generation": 0, "fevals": 0, "val_auc": init_auc, "val_delta": init_delta,
            "best_val_auc": init_auc, "best_val_delta": init_delta, "best_generation": 0,
            "sigma": float(training["sigma0"]),
        }]
        total_rejected = 0
        completed = 0
        patience = 0
        es = cma.CMAEvolutionStrategy(
            encode(start, exponent_hi), float(training["sigma0"]),
            cma_options(args.seed, max_fevals, popsize, training.get("max_std")),
        )
        write_history(out_dir / "history.csv", history)
        write_best(out_dir / "best_params.json", {
            "formula": cfg["formula"], "anchor": args.anchor, "train_seed": args.seed, **best,
        })

    resume_generation = completed
    t_start = time.perf_counter()
    log_every = 32

    min_delta = float(training.get("early_stop_min_delta", 0.0))

    def consider(params, generation, fevals, sigma):
        nonlocal patience
        val_auc, val_delta = validation_means(params, val_tasks)
        improvement = val_delta - best["val_delta"]
        if improvement > 0:
            best.update(params=params, val_auc=val_auc, val_delta=val_delta,
                        generation=generation, fevals=fevals)
        if improvement > min_delta:
            patience = 0
        else:
            patience += 1
        history.append({
            "generation": generation, "fevals": fevals, "val_auc": val_auc, "val_delta": val_delta,
            "best_val_auc": best["val_auc"], "best_val_delta": best["val_delta"],
            "best_generation": best["generation"], "sigma": float(sigma),
        })
        write_history(out_dir / "history.csv", history)
        write_best(out_dir / "best_params.json", {
            "formula": cfg["formula"], "anchor": args.anchor, "train_seed": args.seed, **best,
        })
        stop_after = int(training["early_stop_patience"])
        print(
            f"  gen {generation:6d}  fevals {fevals:7d}  Δ {val_delta:+.4f}  "
            f"best {best['val_delta']:+.4f} @ gen {best['generation']}  "
            f"patience {patience}/{stop_after}  sigma {float(sigma):.3f}",
            flush=True,
        )
        return val_delta

    def persist():
        save_checkpoint(
            checkpoint_path, es, task_rng=task_rng, best=best, history=history,
            total_rejected=total_rejected, completed=completed, patience=patience,
            elapsed_seconds=prior_seconds + (time.perf_counter() - t_start),
        )

    stop_reason = None
    if int(training["early_stop_patience"]) and patience >= int(training["early_stop_patience"]):
        stop_reason = "early_stop"
    while stop_reason is None and not es.stop():
        t_gen = time.perf_counter()
        task, rejected = draw_training_task(
            train_graphs, schedule[completed], task_rng, load_dists=load_dists,
            load_param_ranges=load_param_ranges, budget_ratio_range=budget_ratio_range,
            max_draws=int(training["max_draws"]), K_attacks=int(training["k_train"]), **build,
        )
        total_rejected += rejected
        risk, degree, load = node_features(task["graph"]["neighbors"], task["L0"])
        xs = es.ask()
        rewards = []
        for x in xs:
            params = decode(np.asarray(x, dtype=np.float64), exponent_hi)
            S = allocation(risk, degree, load, params, task["budget_B"])
            rewards.append(score_allocation(task, S))
        es.tell(xs, [-reward for reward in rewards])
        completed += 1
        fevals = int(es.result.evaluations)
        sigma = float(es.sigma)
        if completed % int(training["val_every"]) == 0:
            consider(decode(np.asarray(es.mean, dtype=np.float64), exponent_hi), completed, fevals, sigma)
        if completed % int(training["checkpoint_every"]) == 0:
            persist()
        if completed % log_every == 0 and completed % int(training["val_every"]) != 0:
            elapsed = time.perf_counter() - t_start
            done_now = completed - resume_generation
            rate = done_now / elapsed if elapsed else 0.0
            remaining = max(0.0, (max_fevals / popsize - completed) / rate) if rate else 0.0
            print(
                f"  gen {completed:6d}  fevals {fevals:7d}  "
                f"reward {float(np.mean(rewards)):.3f}  {task['graph_id']} {task['load_dist']} "
                f"B={task['budget_ratio']:.2f}  {time.perf_counter() - t_gen:.1f}s  "
                f"eta {remaining / 3600:.1f}h",
                flush=True,
            )
        if int(training["early_stop_patience"]) and patience >= int(training["early_stop_patience"]):
            print(
                f"  early stop at generation {completed}: validation gain did not "
                f"improve by more than {min_delta:g} for {patience} checks",
                flush=True,
            )
            stop_reason = "early_stop"
            break

    final_params = decode(np.asarray(es.mean, dtype=np.float64), exponent_hi)
    if completed == 0 or history[-1]["generation"] != completed:
        consider(final_params, completed, int(es.result.evaluations), float(es.sigma))
    persist()
    train_seconds = prior_seconds + (time.perf_counter() - t_start)

    meta = dict(
        experiment=cfg["experiment"],
        formula=cfg["formula"],
        anchor=args.anchor,
        train_seed=args.seed,
        hostname=socket.gethostname(),
        finished_at=datetime.now(timezone.utc).isoformat(),
        train_seconds=train_seconds,
        completed_generations=completed,
        fevals=int(es.result.evaluations),
        popsize=popsize,
        max_fevals=max_fevals,
        best_val_auc=best["val_auc"],
        best_val_delta=best["val_delta"],
        best_generation=best["generation"],
        best_fevals=best["fevals"],
        best_params=best["params"],
        start_val_auc=init_auc,
        start_val_delta=init_delta,
        n_val_tasks=len(val_tasks),
        n_val_skipped=len(val_skipped),
        total_rejected_draws=total_rejected,
        stop_reason=stop_reason or ",".join(sorted(es.stop().keys())) or "unknown",
        stop=sorted(es.stop().keys()),
        graphs=graphs_cfg,
        sampling=sampling,
        training=training,
    )
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"  Done in {train_seconds / 3600:.2f} h | best Δ {best['val_delta']:+.4f} "
        f"at generation {best['generation']} (fevals {best['fevals']}) | {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
