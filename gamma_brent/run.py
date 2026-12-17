#!/usr/bin/env python3
"""Multi-start Brent search over γ for S ∝ risk^γ (timed, self-contained).

Does not modify tangco.engine experiment runners. Imports cascade / baselines
read-only. Outputs under gamma_brent/results/.

Cascade accounting (allocation only):
  n_cascade_alloc = n_probe_sims + n_train_auc_evals × |p_grid_train| × K_train
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = HERE / "suite_manifest.json"
DEFAULT_RESULTS = HERE / "results"
DEFAULT_SUMMARY = HERE / "results" / "summary.csv"

STOCK_KEYS = ("uniform", "degree", "load", "lrfsa")


def _pin_threads(n: int) -> None:
    for key in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(n)
    os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache_gamma_brent")


def _loadavg() -> float:
    try:
        return float(os.getloadavg()[0])
    except OSError:
        return float("nan")


def _cpu_model() -> str:
    try:
        out = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if line.startswith("Model name:"):
                return line.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001
        pass
    return platform.processor() or "unknown"


def _gpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-L"], text=True, stderr=subprocess.DEVNULL
        )
        line = out.strip().splitlines()[0] if out.strip() else ""
        return line.split("(UUID", 1)[0].replace("GPU 0:", "").strip() or "none"
    except Exception:  # noqa: BLE001
        return "none"


def load_manifest(path: Path) -> dict[str, Any]:
    with Path(path).open() as fh:
        return json.load(fh)


def expand_jobs(manifest: dict[str, Any], project_root: Path) -> list[dict[str, Any]]:
    from tangco.engine.synthetic_graphs import discover_graph_jobs

    loads = list(manifest.get("loads", ["uniform"]))
    jobs: list[dict[str, Any]] = []

    graphs_cfg = manifest["graphs"]
    graphs_root = project_root / graphs_cfg["root"]
    for gj in discover_graph_jobs(
        graphs_root,
        families=list(graphs_cfg["families"]),
        realizations=[int(r) for r in graphs_cfg["realizations"]],
        family_globs=graphs_cfg.get("family_globs"),
    ):
        for load in loads:
            jobs.append(
                {
                    "job_id": f"{load}__{gj.family}_r{gj.realization_id:02d}",
                    "load_dist": load,
                    "family": gj.family,
                    "realization_id": gj.realization_id,
                    "is_real_world": False,
                    "edgelist_path": str(gj.edgelist_path.relative_to(project_root)),
                    "graph_type": None,
                    "graph_path": None,
                }
            )

    for entry in manifest.get("real_world", []):
        for load in loads:
            fam = str(entry["family"])
            jobs.append(
                {
                    "job_id": f"{load}__{fam}",
                    "load_dist": load,
                    "family": fam,
                    "realization_id": None,
                    "is_real_world": True,
                    "edgelist_path": None,
                    "graph_type": str(entry["graph_type"]),
                    "graph_path": str(entry["path"]),
                }
            )
    return jobs


def parse_only(specs: list[str] | None) -> list[tuple[str | None, str, int | None]]:
    """
    Parse --only filters.

    Forms:
      uniform                 → that load only
      er                      → family er (all loads / realizations in manifest)
      er:09                   → family er, realization 9
      us_power                → real family
      uniform:er:09           → load + family + realization
      uniform:us_power        → load + real family
    """
    if not specs:
        return []
    known_loads = {"uniform", "pareto", "bimodal"}
    out: list[tuple[str | None, str, int | None]] = []
    for spec in specs:
        parts = spec.split(":")
        load: str | None = None
        if parts[0] in known_loads and len(parts) >= 2:
            load = parts[0]
            parts = parts[1:]
        elif parts[0] in known_loads and len(parts) == 1:
            out.append((parts[0], "*", None))
            continue
        family = parts[0]
        rid = int(parts[1]) if len(parts) > 1 else None
        out.append((load, family, rid))
    return out


def job_matches(job: dict[str, Any], filters: list[tuple[str | None, str, int | None]]) -> bool:
    if not filters:
        return True
    for load_f, family_f, rid_f in filters:
        if load_f is not None and job["load_dist"] != load_f:
            continue
        if family_f != "*" and job["family"] != family_f:
            continue
        if rid_f is not None:
            if job["realization_id"] is None or int(job["realization_id"]) != int(rid_f):
                continue
        return True
    return False


def load_seed_for_job(manifest: dict[str, Any], job: dict[str, Any]) -> int:
    if job["is_real_world"]:
        rw = manifest.get("real_world_load_seeds", {})
        return int(rw.get(job["family"], rw.get("default", 1042)))
    seeds = manifest.get("load_seeds", {})
    return int(seeds.get("base", 1000)) + int(job["realization_id"])


def load_graph(job: dict[str, Any], project_root: Path):
    from tangco.engine.graphs import load_edgelist_graph

    if job["is_real_world"]:
        path = project_root / str(job["graph_path"])
        gtype = job["graph_type"]
        if gtype == "edgelist" or path.suffix == ".edgelist":
            return load_edgelist_graph(path)
        from tangco.engine.experiment import build_graph

        return build_graph({"graph_type": gtype}, project_root / "data")
    return load_edgelist_graph(project_root / str(job["edgelist_path"]))


def result_dir(results_root: Path, job: dict[str, Any]) -> Path:
    base = results_root / job["load_dist"] / job["family"]
    if job["realization_id"] is not None:
        return base / f"realization_{int(job['realization_id']):02d}"
    return base


def risk_gamma_allocation(neighbors, L0, B: float, gamma: float) -> np.ndarray:
    from tangco.engine.baselines import _normalize_to_budget, local_risk

    risk = np.maximum(local_risk(neighbors, L0), 1e-12)
    return _normalize_to_budget(np.power(risk, float(gamma)), B)


def equal_subintervals(lo: float, hi: float, n: int) -> list[tuple[float, float]]:
    width = (hi - lo) / n
    return [(lo + i * width, lo + (i + 1) * width) for i in range(n)]


def multi_start_brent(
    auc_fn: Callable[[float], float],
    *,
    gamma_lo: float,
    gamma_hi: float,
    n_starts: int,
    maxiter: int,
    xatol: float,
) -> dict[str, Any]:
    cache: dict[float, float] = {}
    n_evals = 0
    eval_times: list[float] = []

    def _cached(gamma: float) -> float:
        nonlocal n_evals
        key = round(float(gamma), 8)
        if key not in cache:
            t0 = time.perf_counter()
            cache[key] = float(auc_fn(float(gamma)))
            eval_times.append(time.perf_counter() - t0)
            n_evals += 1
        return cache[key]

    starts: list[dict[str, Any]] = []
    best_gamma = None
    best_auc = -np.inf

    for i, (a, b) in enumerate(equal_subintervals(gamma_lo, gamma_hi, n_starts)):
        res = minimize_scalar(
            lambda g, _f=_cached: -_f(g),
            bounds=(a, b),
            method="bounded",
            options={"maxiter": int(maxiter), "xatol": float(xatol)},
        )
        g_star = float(res.x)
        auc_star = float(_cached(g_star))
        starts.append(
            {
                "start_id": i,
                "bracket": [float(a), float(b)],
                "gamma": g_star,
                "train_auc": auc_star,
                "success": bool(res.success),
                "nfev": int(getattr(res, "nfev", 0) or 0),
                "message": str(res.message),
            }
        )
        if auc_star > best_auc:
            best_auc = auc_star
            best_gamma = g_star
        trajectory.append((time.perf_counter()-origin, float(best_auc), float(best_gamma)))

    assert best_gamma is not None
    eval_t = np.asarray(eval_times, dtype=float)
    return {
        "gamma_star": float(best_gamma),
        "train_auc_star": float(best_auc),
        "n_train_auc_evals": int(n_evals),
        "starts": starts,
        "gamma_lo": float(gamma_lo),
        "gamma_hi": float(gamma_hi),
        "n_starts": int(n_starts),
        "maxiter": int(maxiter),
        "xatol": float(xatol),
        "eval_t_median": float(np.median(eval_t)) if eval_t.size else float("nan"),
        "eval_t_cv": (
            float(np.std(eval_t, ddof=1) / np.mean(eval_t))
            if eval_t.size > 1 and np.mean(eval_t) > 0
            else float("nan")
        ),
    }


def run_one(
    job: dict[str, Any],
    manifest: dict[str, Any],
    project_root: Path,
    results_root: Path,
    *,
    skip_existing: bool,
    verbose: bool,
) -> Path:
    from tangco.engine.attacks import precompute_attacks
    from tangco.engine.baselines import baseline_allocations
    from tangco.engine.cascade import _simulate_cascade_csr
    from tangco.engine.csr import neighbors_to_csr
    from tangco.engine.eval_methods import evaluate_all_methods
    from tangco.engine.evaluation import auto_p_grid_train, estimate_auc
    from tangco.engine.graphs import sample_loads

    out_dir = result_dir(results_root, job)
    meta_path = out_dir / "run_meta.json"
    result_path = out_dir / "result.json"
    if skip_existing and meta_path.is_file() and result_path.is_file():
        if verbose:
            print(f"[skip] {job['job_id']}")
        return out_dir

    train_cfg = manifest["training"]
    eval_cfg = manifest["eval"]
    search_cfg = manifest["gamma_search"]
    budget_ratio = float(manifest["budget_ratio"])
    load_mean = float(manifest.get("load_mean", 250.0))

    k_train = int(train_cfg["k_train"])
    train_seed = int(train_cfg["train_seed"])
    probe_k = int(train_cfg.get("p_grid_probe_k", 20))
    probe_seed = int(train_cfg.get("p_grid_probe_seed", 0))
    k_eval = int(eval_cfg["k_eval"])
    attack_seed = int(eval_cfg["attack_seed"])
    p_grid_eval = np.linspace(
        float(eval_cfg["p_min"]),
        float(eval_cfg["p_max"]),
        int(eval_cfg["p_points"]),
    )

    neighbors, n, edges = load_graph(job, project_root)
    e = len(edges)
    load_seed = load_seed_for_job(manifest, job)
    l0 = sample_loads(n, dist=job["load_dist"], mean=load_mean, seed=load_seed)
    budget = budget_ratio * float(l0.sum())
    baselines = baseline_allocations(neighbors, l0, budget)

    load_start = _loadavg()
    host_meta = {
        "hostname": socket.gethostname(),
        "cpu_model": _cpu_model(),
        "nproc": os.cpu_count(),
        "gpu": _gpu_name(),
        "num_threads": int(os.environ.get("NUMBA_NUM_THREADS", "0")),
        "loadavg_start": load_start,
        "platform": platform.platform(),
    }

    if verbose:
        print(
            f"[{job['job_id']}] N={n} E={e} load={job['load_dist']} "
            f"B={budget:.0f} threads={host_meta['num_threads']}"
        )

    # Warm Numba outside timed search.
    indptr, indices = neighbors_to_csr(neighbors)
    warm = np.zeros(n, dtype=np.bool_)
    warm[0] = True
    _ = _simulate_cascade_csr(
        indptr,
        indices,
        np.asarray(l0, dtype=np.float64),
        np.asarray(baselines["lrfsa"], dtype=np.float64),
        warm,
    )

    # --- Timed allocation search -------------------------------------------------
    global trajectory, origin
    trajectory = []
    origin = t_search0 = time.perf_counter()

    p_coarse = np.linspace(0.0, 1.0, 41)
    n_probe_sims = int(len(p_coarse) * probe_k)
    p_grid_train = auto_p_grid_train(
        neighbors,
        l0,
        baselines["lrfsa"],
        p_coarse=p_coarse,
        K=probe_k,
        seed=probe_seed,
    )
    attacks_train = precompute_attacks(n, p_grid_train, k_train, seed=train_seed)

    def train_auc(gamma: float) -> float:
        S = risk_gamma_allocation(neighbors, l0, budget, gamma)
        return float(estimate_auc(neighbors, l0, S, p_grid_train, attacks_by_p=attacks_train)[0])

    search = multi_start_brent(
        train_auc,
        gamma_lo=float(search_cfg["gamma_lo"]),
        gamma_hi=float(search_cfg["gamma_hi"]),
        n_starts=int(search_cfg["n_starts"]),
        maxiter=int(search_cfg["maxiter_per_start"]),
        xatol=float(search_cfg["xatol"]),
    )
    wall_seconds_search = time.perf_counter() - t_search0

    n_train_auc_evals = int(search["n_train_auc_evals"])
    n_p_train = int(len(p_grid_train))
    n_cascade_alloc = int(
        n_probe_sims + n_train_auc_evals * n_p_train * k_train
    )
    gamma_star = float(search["gamma_star"])
    S_star = risk_gamma_allocation(neighbors, l0, budget, gamma_star)

    if verbose:
        print(
            f"  γ*={gamma_star:.4f} train_AUC={search['train_auc_star']:.4f} "
            f"evals={n_train_auc_evals} n_cascade_alloc={n_cascade_alloc} "
            f"search={wall_seconds_search:.1f}s"
        )

    # --- Timed eval / report -----------------------------------------------------
    S_methods = dict(baselines)
    S_methods["risk_gamma_star"] = S_star
    n_cascade_eval = int(len(S_methods) * len(p_grid_eval) * k_eval)

    t_eval0 = time.perf_counter()
    eval_results = evaluate_all_methods(
        neighbors,
        l0,
        budget,
        S_methods,
        p_grid_eval=p_grid_eval,
        K_eval=k_eval,
        seed=attack_seed,
        record_cascade_stats=False,
        verbose=False,
        show_progress=verbose,
        progress_desc=job["job_id"],
    )
    wall_seconds_eval = time.perf_counter() - t_eval0
    load_end = _loadavg()

    best_heur = max(STOCK_KEYS, key=lambda m: float(eval_results[m]["auc"]))
    auc_gamma = float(eval_results["risk_gamma_star"]["auc"])
    auc_best = float(eval_results[best_heur]["auc"])

    rejected = bool(
        (
            np.isfinite(search["eval_t_cv"])
            and float(search["eval_t_cv"]) > 0.15
        )
        or (
            np.isfinite(load_start)
            and host_meta["num_threads"] > 0
            and load_start > float(host_meta["num_threads"])
        )
        or (
            np.isfinite(load_end)
            and host_meta["num_threads"] > 0
            and load_end > float(host_meta["num_threads"])
        )
    )

    result = {
        "job_id": job["job_id"],
        "gamma_star": gamma_star,
        "auc_gamma": auc_gamma,
        "best_heuristic": best_heur,
        "auc_best_heur": auc_best,
        "train_auc_star": float(search["train_auc_star"]),
        "methods": {
            name: {
                "auc": float(res["auc"]),
                "p_star": float(res["p_star"]) if res["p_star"] is not None else None,
            }
            for name, res in eval_results.items()
        },
        "search": search,
    }

    meta = {
        "experiment": "gamma_brent_multistart",
        "job_id": job["job_id"],
        "load_dist": job["load_dist"],
        "family": job["family"],
        "realization_id": job["realization_id"],
        "is_real_world": job["is_real_world"],
        "n_nodes": int(n),
        "n_edges": int(e),
        "budget_ratio": budget_ratio,
        "load_seed": load_seed,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "host": host_meta,
        "loadavg_end": load_end,
        "rejected": rejected,
        "wall_seconds_search": float(wall_seconds_search),
        "wall_seconds_eval": float(wall_seconds_eval),
        "wall_seconds": float(wall_seconds_search + wall_seconds_eval),
        "train": {
            "k_train": k_train,
            "train_seed": train_seed,
            "p_grid_train": [float(x) for x in p_grid_train],
            "p_grid_from": "lrfsa",
            "n_probe_sims": n_probe_sims,
            "probe_k": probe_k,
            "probe_p_points": int(len(p_coarse)),
        },
        "eval": {
            "k_eval": k_eval,
            "attack_seed": attack_seed,
            "p_grid": [float(x) for x in p_grid_eval],
            "n_cascade_eval": n_cascade_eval,
        },
        "cascade_accounting": {
            "n_train_auc_evals": n_train_auc_evals,
            "n_p_train": n_p_train,
            "k_train": k_train,
            "n_probe_sims": n_probe_sims,
            "n_cascade_alloc": n_cascade_alloc,
            "formula": "n_probe_sims + n_train_auc_evals * n_p_train * k_train",
        },
        "gamma_search": search_cfg,
        "gamma_star": gamma_star,
        "auc_gamma": auc_gamma,
        "auc_best_heur": auc_best,
        "best_heuristic": best_heur,
        "starts": search["starts"],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    if verbose:
        print(
            f"  [ok] heur={best_heur}:{auc_best:.4f} γ*={gamma_star:.4f}:{auc_gamma:.4f} "
            f"rejected={rejected}"
        )
    return out_dir


def _tangco_auc(
    project_root: Path,
    tangco_root: Path,
    load_dist: str,
    family: str,
    realization_id: int | None,
) -> float:
    """Max learned_gnn.auc over anchors/seeds under Phase-0 results (read-only)."""
    budget_token = "B075"
    base = tangco_root / f"gnn_{load_dist}_{budget_token}" / family
    if realization_id is not None:
        base = base / f"realization_{int(realization_id):02d}"
    if not base.is_dir():
        return float("nan")
    best = float("nan")
    for result_path in base.glob("anchor_*/train_seed_*/result.json"):
        try:
            data = json.loads(result_path.read_text())
            auc = data.get("learned_gnn", {}).get("auc")
            if auc is None:
                continue
            auc_f = float(auc)
            if not np.isfinite(best) or auc_f > best:
                best = auc_f
        except Exception:  # noqa: BLE001
            continue
    return best


def summarize(
    results_root: Path,
    project_root: Path,
    manifest: dict[str, Any],
    out_csv: Path,
) -> Path:
    tangco_root = project_root / manifest.get("tangco_results_root", "results")
    rows: list[dict[str, Any]] = []
    for meta_path in sorted(results_root.glob("*/*/run_meta.json")) + sorted(
        results_root.glob("*/*/realization_*/run_meta.json")
    ):
        meta = json.loads(meta_path.read_text())
        load_dist = meta["load_dist"]
        family = meta["family"]
        rid = meta.get("realization_id")
        auc_tangco = _tangco_auc(project_root, tangco_root, load_dist, family, rid)
        host = meta.get("host", {})
        accounting = meta.get("cascade_accounting", {})
        rows.append(
            {
                "load": load_dist,
                "family": family,
                "realization": "" if rid is None else int(rid),
                "gamma_star": meta.get("gamma_star"),
                "auc_gamma": meta.get("auc_gamma"),
                "auc_best_heur": meta.get("auc_best_heur"),
                "best_heuristic": meta.get("best_heuristic"),
                "auc_tangco": auc_tangco,
                "n_cascade_alloc": accounting.get("n_cascade_alloc"),
                "n_train_auc_evals": accounting.get("n_train_auc_evals"),
                "wall_seconds_search": meta.get("wall_seconds_search"),
                "wall_seconds_eval": meta.get("wall_seconds_eval"),
                "host": host.get("hostname"),
                "rejected": meta.get("rejected"),
            }
        )

    # Deduplicate if both glob patterns hit the same file.
    seen: set[str] = set()
    unique_rows: list[dict[str, Any]] = []
    for row in rows:
        key = f"{row['load']}|{row['family']}|{row['realization']}"
        if key in seen:
            continue
        seen.add(key)
        unique_rows.append(row)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "load",
        "family",
        "realization",
        "gamma_star",
        "auc_gamma",
        "auc_best_heur",
        "best_heuristic",
        "auc_tangco",
        "n_cascade_alloc",
        "n_train_auc_evals",
        "wall_seconds_search",
        "wall_seconds_eval",
        "host",
        "rejected",
    ]
    with out_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(unique_rows)
    print(f"Wrote {out_csv} ({len(unique_rows)} rows)")
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--only", nargs="+", default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--summary-csv", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    threads = int(
        args.threads
        if args.threads is not None
        else manifest.get("training", {}).get("num_threads", 16)
    )
    _pin_threads(threads)

    if args.summarize:
        summarize(args.results_root, args.project_root, manifest, args.summary_csv)
        return

    jobs = expand_jobs(manifest, args.project_root)
    filters = parse_only(args.only)
    jobs = [j for j in jobs if job_matches(j, filters)]
    print(f"Jobs: {len(jobs)} (threads={threads})")
    if args.dry_run:
        for j in jobs:
            print(f"  would run {j['job_id']}")
        return

    for job in jobs:
        run_one(
            job,
            manifest,
            args.project_root,
            args.results_root,
            skip_existing=args.skip_existing,
            verbose=not args.quiet,
        )


if __name__ == "__main__":
    main()
