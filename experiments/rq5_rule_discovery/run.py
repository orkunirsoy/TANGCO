"""Fit one local allocation rule on one graph.

    python experiments/rq5_rule_discovery/run.py \\
        --load uniform --formula multiplicative --band lrfsa --seed 0 --only er:01

    python experiments/rq5_rule_discovery/run.py --load uniform --formula additive --band uniform --seed 0 --dry-run

One process is one load, one formula, one band, and one or more seeds. The
graph list defaults to the CMA-ES ablation cells. This does not call the
diagonal per-node CMA-ES in tangco.engine.training.
"""

from __future__ import annotations

import argparse
import csv
import json
import socket
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
for path in (PROJECT_ROOT, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from tangco.engine.baseline_sweep import load_seed_for_realization, p_grid_from_manifest
from tangco.engine.baselines import baseline_allocations
from tangco.engine.cascade import _simulate_cascade_csr
from tangco.engine.csr import neighbors_to_csr
from tangco.engine.eval_methods import evaluate_all_methods
from tangco.engine.evaluation import auto_p_grid_train
from tangco.engine.gnn_sweep import GnnJob, load_graph_for_job, load_seed_for_job
from tangco.engine.graphs import sample_loads
from tangco.engine.synthetic_graphs import discover_graph_jobs

from formulas import FORMULAS
from search import search


@dataclass(frozen=True)
class Job:
    load: str
    budget_ratio: float
    formula: str
    band: str
    train_seed: int
    family: str
    realization_id: int | None
    edgelist_path: Path | None
    graph_type: str | None
    graph_path: Path | None

    @property
    def graph_name(self) -> str:
        if self.realization_id is None:
            return self.family
        return f"{self.family}:{self.realization_id:02d}"

    @property
    def name(self) -> str:
        return f"{self.load_tag}/{self.graph_name}/{self.formula}/band_{self.band}/seed_{self.train_seed}"

    @property
    def load_tag(self) -> str:
        return f"{self.load}_B{round(self.budget_ratio * 100):03d}"

    def output_dir(self, results_root: Path) -> Path:
        parts = [self.load_tag, self.family]
        if self.realization_id is not None:
            parts.append(f"realization_{self.realization_id:02d}")
        parts.extend([self.formula, f"band_{self.band}", f"train_seed_{self.train_seed:02d}"])
        return results_root.joinpath(*parts)


def load_config(path: Path) -> dict:
    with Path(path).open() as fh:
        return json.load(fh)


def _parse_only(specs: list[str]) -> list[tuple[str, int | None]]:
    parsed = []
    for spec in specs:
        parts = spec.split(":")
        if len(parts) == 1:
            parsed.append((parts[0], None))
        elif len(parts) == 2:
            parsed.append((parts[0], int(parts[1])))
        else:
            raise ValueError(f"invalid --only {spec!r}; expected family or family:realization")
    return parsed


def _matches(job: Job, only: list[tuple[str, int | None]]) -> bool:
    if not only:
        return True
    for family, realization in only:
        if job.family != family:
            continue
        if realization is None or job.realization_id == realization:
            return True
    return False


def expand_jobs(manifest: dict, project_root: Path, load: str, budget_ratio: float, formula: str, band: str, seeds: list[int], only: list[str] | None) -> list[Job]:
    filters = _parse_only(only or [])
    graphs_cfg = manifest["graphs"]
    graph_jobs = discover_graph_jobs(
        project_root / graphs_cfg["root"],
        families=list(graphs_cfg["families"]),
        realizations=[int(r) for r in graphs_cfg["realizations"]],
        family_globs=graphs_cfg.get("family_globs"),
    )
    jobs: list[Job] = []
    for graph in graph_jobs:
        for seed in seeds:
            job = Job(
                load=load,
                budget_ratio=budget_ratio,
                formula=formula,
                band=band,
                train_seed=seed,
                family=graph.family,
                realization_id=graph.realization_id,
                edgelist_path=graph.edgelist_path,
                graph_type=None,
                graph_path=None,
            )
            if _matches(job, filters):
                jobs.append(job)
    for entry in manifest["real_world"]:
        for seed in seeds:
            job = Job(
                load=load,
                budget_ratio=budget_ratio,
                formula=formula,
                band=band,
                train_seed=seed,
                family=str(entry["family"]),
                realization_id=None,
                edgelist_path=None,
                graph_type=str(entry["graph_type"]),
                graph_path=project_root / entry["path"],
            )
            if _matches(job, filters):
                jobs.append(job)
    return jobs


def _graph_handle(job: Job) -> GnnJob:
    """Same graph object the ablation loader expects. The anchor field is unused."""
    return GnnJob(
        family=job.family,
        anchor=job.band,
        train_seed=job.train_seed,
        realization_id=job.realization_id,
        edgelist_path=job.edgelist_path,
        graph_type=job.graph_type,
        graph_path=job.graph_path,
    )


def _write_history(path: Path, history: list[dict]) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["fevals", "val_auc", "best_val_auc", "sigma", "seconds", "n_cascade"])
        writer.writeheader()
        writer.writerows(history)


def run_job(job: Job, manifest: dict, project_root: Path, results_root: Path, max_fevals: int | None) -> None:
    out_dir = job.output_dir(results_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    search_cfg = manifest["search"]
    condition = manifest["condition"]
    handle = _graph_handle(job)
    data_dir = project_root / "data"

    print(f"== {job.name}")
    neighbors, n_nodes, _edges = load_graph_for_job(handle, project_root, data_dir)
    if job.realization_id is None:
        load_seed = load_seed_for_job(manifest, handle)
    else:
        load_seed = load_seed_for_realization(manifest, job.realization_id)
    L0 = sample_loads(n_nodes, dist=job.load, mean=float(condition["load_mean"]), seed=load_seed)
    budget = float(job.budget_ratio) * float(L0.sum())
    baselines = baseline_allocations(neighbors, L0, budget)

    indptr, indices = neighbors_to_csr(neighbors)
    _simulate_cascade_csr(indptr, indices, L0, np.zeros_like(L0), np.zeros(n_nodes, dtype=np.bool_))

    print(f"  band from {job.band}")
    p_grid_train = auto_p_grid_train(neighbors, L0, baselines[job.band], K=20, seed=0)
    print(f"  training band [{p_grid_train[0]:.3f}, {p_grid_train[-1]:.3f}]  ({len(p_grid_train)} points)")

    t0 = time.perf_counter()
    found = search(
        neighbors,
        L0,
        budget,
        job.formula,
        job.band,
        p_grid_train,
        train_seed=job.train_seed,
        max_fevals=int(max_fevals if max_fevals is not None else search_cfg["max_fevals"]),
        sigma0=float(search_cfg["sigma0"]),
        k_train=int(search_cfg["k_train"]),
        k_val=int(search_cfg["k_val"]),
        val_seed=int(search_cfg["val_seed"]),
        exponent_hi=float(search_cfg["exponent_hi"]),
        refresh_generations=int(search_cfg["refresh_generations"]),
    )
    train_seconds = time.perf_counter() - t0

    eval_cfg = manifest["eval"]
    p_grid_eval = p_grid_from_manifest(eval_cfg)
    methods = {"parametric": found["best_S"], **baselines}
    print(f"  evaluating on p in [{p_grid_eval[0]:.2f}, {p_grid_eval[-1]:.2f}]")
    evaluated = evaluate_all_methods(
        neighbors,
        L0,
        budget,
        methods,
        p_grid_eval,
        K_eval=int(eval_cfg["k_eval"]),
        seed=int(eval_cfg["attack_seed"]),
        record_cascade_stats=False,
        verbose=True,
    )

    k_train = int(search_cfg["k_train"])
    k_val = int(search_cfg["k_val"])
    n_band = len(p_grid_train)
    result = {
        "formula": job.formula,
        "band": job.band,
        "load": job.load,
        "budget_ratio": job.budget_ratio,
        "family": job.family,
        "realization": job.realization_id,
        "train_seed": job.train_seed,
        "n_nodes": n_nodes,
        "budget": budget,
        "load_seed": load_seed,
        "params": found["best_params"],
        "init_params": found["init_params"],
        "val_auc": found["val_auc"],
        "eval_auc": evaluated["parametric"]["auc"],
        "heuristic_auc": {name: evaluated[name]["auc"] for name in ("uniform", "degree", "load", "lrfsa")},
        "n_reward_evals": found["n_reward_evals"],
        "stop": found["stop"],
        "n_val_evals": found["n_val_evals"],
        "n_cascade_reward": found["n_reward_evals"] * n_band * k_train,
        "n_cascade_val": found["n_val_evals"] * n_band * k_val,
        "n_cascade_band_probe": 41 * 20,
        "popsize": found["popsize"],
        "lambda_n": found["lambda_n"],
        "p_grid_train": [float(p_grid_train[0]), float(p_grid_train[-1]), n_band],
        "train_seconds": train_seconds,
        # Cost up to the selected solution (and to within 0.001/0.005 of it),
        # measured inside search() from its first line. train_seconds is the
        # whole search, so use these when charging the rule only for what it needed.
        "best_at": found["best_at"],
        "within_at": found["within_at"],
    }
    np.save(out_dir / "best_S.npy", found["best_S"])
    _write_history(out_dir / "train_metrics.csv", found["history"])
    with (out_dir / "result.json").open("w") as fh:
        json.dump(result, fh, indent=2)
    meta = {
        "host": socket.gethostname(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "train_seconds": train_seconds,
        "job": job.name,
    }
    with (out_dir / "run_meta.json").open("w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"  eval_auc={result['eval_auc']:.4f}  wrote {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--results-root", type=Path, default=HERE / "results")
    parser.add_argument("--load", required=True, choices=["uniform", "pareto", "bimodal"])
    parser.add_argument("--budget-ratio", type=float, default=None, help="defaults to condition.budget_ratio in the config")
    parser.add_argument("--formula", required=True, choices=FORMULAS)
    parser.add_argument("--band", required=True, choices=["uniform", "lrfsa"])
    parser.add_argument("--seed", type=int, nargs="+", required=True)
    parser.add_argument("--only", nargs="*", default=None, help="family or family:realization")
    parser.add_argument("--max-fevals", type=int, default=None, help="override the 6400 reward cap")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    manifest = load_config(args.config)
    if args.load not in manifest["loads"]:
        raise ValueError(f"{args.load} is not listed in the config")
    jobs = expand_jobs(
        manifest,
        PROJECT_ROOT,
        args.load,
        float(args.budget_ratio if args.budget_ratio is not None else manifest["condition"]["budget_ratio"]),
        args.formula,
        args.band,
        args.seed,
        args.only,
    )
    if not jobs:
        raise SystemExit("no jobs matched")
    if args.dry_run:
        for job in jobs:
            print(job.name)
        print(f"{len(jobs)} jobs")
        return

    for job in jobs:
        result_path = job.output_dir(args.results_root) / "result.json"
        if args.skip_existing and result_path.is_file():
            print(f"skip {job.name}")
            continue
        run_job(job, manifest, PROJECT_ROOT, args.results_root, args.max_fevals)


if __name__ == "__main__":
    main()
