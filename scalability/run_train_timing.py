#!/usr/bin/env python3
"""Run one size-scaling TANGCO timing job without editing tangco.engine.

Imports train_gnn_reinforce and writes per-iteration timing.csv under
scalability/results/. Early stopping is disabled; checkpoints are off.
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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_MANIFEST = Path(__file__).resolve().parent / "size_suite_manifest.json"
DEFAULT_GRAPHS = Path(__file__).resolve().parent / "graphs"
DEFAULT_RESULTS = Path(__file__).resolve().parent / "results"

TIMING_COLUMNS = (
    "iter",
    "sigma",
    "reward_mean",
    "val_auc",
    "loss",
    "iter_t",
    "sim_t",
    "gnn_t",
)


def _pin_threads(n: int) -> None:
    for key in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(n)
    os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache_scalability")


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


def _edgelist_path(graphs_root: Path, job: dict) -> Path:
    return graphs_root / str(job["family"]) / f"{job['graph_id']}.edgelist"


def _result_dir(results_root: Path, job: dict) -> Path:
    return results_root / str(job["family"]) / str(job["graph_id"])


def write_timing_csv(path: Path, logs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=TIMING_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in logs:
            writer.writerow({k: row.get(k, "") for k in TIMING_COLUMNS})


def summarize_logs(logs: list[dict], warmup_discard: int, iters: int) -> dict:
    timed = [r for r in logs if int(r.get("iter", 0)) > int(warmup_discard)]
    if not timed:
        timed = list(logs)
    iter_t = np.array([float(r["iter_t"]) for r in timed if r.get("iter_t") is not None], dtype=float)
    sim_t = np.array([float(r["sim_t"]) for r in timed if r.get("sim_t") is not None], dtype=float)
    gnn_t = np.array([float(r["gnn_t"]) for r in timed if r.get("gnn_t") is not None], dtype=float)
    med = float(np.median(iter_t)) if iter_t.size else float("nan")
    cv = float(np.std(iter_t, ddof=1) / np.mean(iter_t)) if iter_t.size > 1 else float("nan")
    return {
        "n_iters_logged": len(logs),
        "warmup_discard": int(warmup_discard),
        "median_iter_t": med,
        "mean_iter_t": float(np.mean(iter_t)) if iter_t.size else float("nan"),
        "iter_t_cv": cv,
        "median_sim_t": float(np.median(sim_t)) if sim_t.size else float("nan"),
        "median_gnn_t": float(np.median(gnn_t)) if gnn_t.size else float("nan"),
        "sim_share": float(np.median(sim_t) / med) if sim_t.size and med > 0 else float("nan"),
        "gnn_share": float(np.median(gnn_t) / med) if gnn_t.size and med > 0 else float("nan"),
        "estimated_train_seconds": float(iters * med) if np.isfinite(med) else float("nan"),
    }


def run_one(
    job: dict,
    *,
    graphs_root: Path,
    results_root: Path,
    training: dict,
    device: str,
    skip_existing: bool,
) -> Path:
    out_dir = _result_dir(results_root, job)
    meta_path = out_dir / "run_meta.json"
    if skip_existing and meta_path.is_file() and (out_dir / "timing.csv").is_file():
        print(f"[skip] {job['graph_id']}")
        return out_dir

    from tangco.engine.baselines import baseline_allocations
    from tangco.engine.cascade import _simulate_cascade_csr
    from tangco.engine.csr import neighbors_to_csr
    from tangco.engine.evaluation import auto_p_grid_train
    from tangco.engine.graphs import load_edgelist_graph, sample_loads
    from tangco.engine.training import train_gnn_reinforce

    edgelist = _edgelist_path(graphs_root, job)
    if not edgelist.is_file():
        raise FileNotFoundError(f"Missing edgelist: {edgelist}")

    neighbors, n, edges = load_edgelist_graph(edgelist)
    e = len(edges)
    mean_degree = 2.0 * e / n
    load_dist = str(training.get("load_dist", "uniform"))
    budget_ratio = float(training.get("budget_ratio", 0.75))
    anchor = str(training.get("anchor", "uniform"))
    train_seed = int(training.get("train_seed", 0))
    iters = int(training.get("iters", 50))
    batch_size = int(training.get("batch_size", 32))
    k_train = int(training.get("k_train", 10))
    k_val = int(training.get("k_val", 30))
    warmup_discard = int(training.get("warmup_discard", 3))

    l0 = sample_loads(n, load_dist, mean=250.0, seed=43)
    budget = budget_ratio * float(l0.sum())
    baselines = baseline_allocations(neighbors, l0, budget)
    if anchor not in baselines:
        raise ValueError(f"Unknown anchor {anchor!r}")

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

    # Warm Numba cascade kernel outside the timed training loop.
    indptr, indices = neighbors_to_csr(neighbors)
    warm_attack = np.zeros(n, dtype=np.bool_)
    warm_attack[0] = True
    _ = _simulate_cascade_csr(
        indptr,
        indices,
        np.asarray(l0, dtype=np.float64),
        np.asarray(baselines[anchor], dtype=np.float64),
        warm_attack,
    )

    p_grid_train = auto_p_grid_train(neighbors, l0, baselines[anchor], K=20, seed=0)

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    best_S, logs, _ = train_gnn_reinforce(
        neighbors,
        l0,
        budget,
        p_grid_train,
        baselines[anchor],
        K_train=k_train,
        train_seed=train_seed,
        iters=iters,
        batch_size=batch_size,
        device=device,
        K_val=k_val,
        early_stop_patience=0,
        checkpoint_path=None,
        verbose=False,
        show_progress=True,
        progress_desc=f"{job['graph_id']} timing",
    )
    wall_seconds = time.perf_counter() - t0
    load_end = _loadavg()

    write_timing_csv(out_dir / "timing.csv", logs)
    timing_summary = summarize_logs(logs, warmup_discard, iters)
    meta = {
        "graph_id": job["graph_id"],
        "family": job["family"],
        "display_name": job.get("display_name", job["graph_id"]),
        "suite": "real" if str(job.get("family")) == "real" else "synthetic_size",
        "requested_N": int(job["N"]),
        "n_nodes": int(n),
        "n_edges": int(e),
        "mean_degree": float(mean_degree),
        "budget_ratio": budget_ratio,
        "load_dist": load_dist,
        "anchor": anchor,
        "train_seed": train_seed,
        "iters": iters,
        "batch_size": batch_size,
        "k_train": k_train,
        "device": device,
        "p_grid_train": [float(x) for x in p_grid_train],
        "wall_seconds": float(wall_seconds),
        "loadavg_end": load_end,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "host": host_meta,
        "timing": timing_summary,
        "best_S_sum": float(np.sum(best_S)),
        "rejected": bool(
            (np.isfinite(timing_summary["iter_t_cv"]) and timing_summary["iter_t_cv"] > 0.15)
            or (np.isfinite(load_start) and load_start > float(host_meta["num_threads"]))
            or (np.isfinite(load_end) and load_end > float(host_meta["num_threads"]))
        ),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    np.save(out_dir / "best_S.npy", best_S)
    print(
        f"[ok] {job['graph_id']} N={n} E={e} "
        f"median_iter_t={timing_summary['median_iter_t']:.3f}s "
        f"est={timing_summary['estimated_train_seconds']:.1f}s "
        f"cv={timing_summary['iter_t_cv']:.3f} rejected={meta['rejected']}"
    )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--graphs-root", type=Path, default=DEFAULT_GRAPHS)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    training = dict(manifest.get("training", {}))
    threads = int(args.threads if args.threads is not None else training.get("num_threads", 16))
    _pin_threads(threads)

    jobs = list(manifest["jobs"])
    if args.only:
        want = set(args.only)
        jobs = [j for j in jobs if j["graph_id"] in want]
        missing = want - {j["graph_id"] for j in jobs}
        if missing:
            raise SystemExit(f"Unknown --only graph IDs: {sorted(missing)}")

    for job in jobs:
        run_one(
            job,
            graphs_root=args.graphs_root,
            results_root=args.results_root,
            training=training,
            device=args.device,
            skip_existing=args.skip_existing,
        )


if __name__ == "__main__":
    main()
