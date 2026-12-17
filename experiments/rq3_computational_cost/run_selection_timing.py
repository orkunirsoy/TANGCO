"""Timing primitives for Figure 1b."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import _env  # noqa: F401  (cache dir and sys.path before numba)

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
DEFAULT_MANIFEST = HERE / "manifest.json"
DEFAULT_RESULTS = HERE / "results"
ANCHORS = ("uniform", "lrfsa")


def _pin_threads(n: int) -> None:
    for key in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(n)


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
        out = subprocess.check_output(["nvidia-smi", "-L"], text=True, stderr=subprocess.DEVNULL)
        line = out.strip().splitlines()[0] if out.strip() else ""
        return line.split("(UUID", 1)[0].replace("GPU 0:", "").strip() or "none"
    except Exception:  # noqa: BLE001
        return "none"


def _median_reps(times: list[float], *, warm: int = 1) -> float:
    use = times[warm:] if len(times) > warm else times
    return float(np.median(np.asarray(use, dtype=float)))


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sync(device: str) -> None:
    import torch

    if device == "cuda":
        torch.cuda.synchronize()


def _require(paths: list[Path]) -> None:
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing files:\n  " + "\n  ".join(missing))


def _fill(template: str, **values: str) -> str:
    out = template
    for key, value in values.items():
        out = out.replace("{" + key + "}", value)
    return out


def time_heuristics(neighbors, l0, budget, n_reps: int) -> tuple[dict, dict[str, np.ndarray], float]:
    from tangco.engine.baselines import baseline_allocations

    times: list[float] = []
    baselines = None
    for _ in range(n_reps + 1):
        t0 = time.perf_counter()
        baselines = baseline_allocations(neighbors, l0, budget)
        times.append(time.perf_counter() - t0)
    assert baselines is not None
    median = _median_reps(times)
    return baselines, {
        "n_reps": n_reps,
        "warm_discarded": 1,
        "median_seconds": median,
        "all_seconds": times,
    }, median


def time_global_forward(policy, policy_mod, context_mod, neighbors, l0, base_logits, budget, device: str, n_reps: int):
    """Features, context vector, and one forward pass."""
    import torch
    from tangco.engine.allocation import allocation_from_logits
    from tangco.engine.graphs import compute_node_features

    dev = torch.device(device)
    src, dst, inv_deg = policy_mod.build_graph_wiring(neighbors)
    src_t, dst_t, inv_t = src.to(dev), dst.to(dev), inv_deg.to(dev)
    degrees = context_mod.node_degrees(neighbors)

    def once():
        x = torch.from_numpy(compute_node_features(neighbors, l0, extended=True)).to(dev)
        context = torch.from_numpy(context_mod.compute_context(l0, degrees, budget)).to(dev)
        with torch.no_grad():
            delta = policy(x, context=context, src=src_t, dst=dst_t, inv_deg=inv_t)
        allocation, _, _ = allocation_from_logits(
            delta, base_logits, budget, tau=1.0, sigma=0.0, device=device,
        )
        return allocation

    once()
    _sync(device)
    times: list[float] = []
    allocation = None
    for _ in range(n_reps + 1):
        t0 = time.perf_counter()
        allocation = once()
        _sync(device)
        times.append(time.perf_counter() - t0)
    return allocation, _median_reps(times), times


def time_evaluations(neighbors, l0, allocations: dict[str, np.ndarray], attacks, p_grid, n_reps: int):
    from tangco.engine.evaluation import estimate_auc

    rows = []
    for name, allocation in allocations.items():
        times: list[float] = []
        auc = None
        for _ in range(n_reps):
            t0 = time.perf_counter()
            auc, _curve = estimate_auc(neighbors, l0, allocation, p_grid, attacks_by_p=attacks)
            times.append(time.perf_counter() - t0)
        rows.append({
            "name": name,
            "auc": float(auc),
            "median_seconds": float(np.median(times)),
            "all_seconds": times,
        })
    t0 = time.perf_counter()
    winner = max(rows, key=lambda row: row["auc"])["name"]
    compare_seconds = time.perf_counter() - t0
    return rows, winner, compare_seconds


def _selection_block(precompute_seconds, rows, winner, compare_seconds) -> dict:
    eval_seconds = float(sum(row["median_seconds"] for row in rows))
    return {
        "precompute_seconds": precompute_seconds,
        "candidates": rows,
        "winner": winner,
        "compare_seconds": compare_seconds,
        "eval_seconds": eval_seconds,
        "selection_seconds": precompute_seconds + eval_seconds + compare_seconds,
    }


def _load_policy_state(path: Path, builder, device: str):
    import torch

    t0 = time.perf_counter()
    ckpt = torch.load(path, map_location=device, weights_only=True)
    policy = builder(ckpt)
    state = ckpt.get("best_policy_state") or ckpt.get("policy")
    if state is None:
        raise KeyError(f"No policy state in {path}")
    policy.load_state_dict(state)
    policy.eval()
    return policy.to(torch.device(device)), time.perf_counter() - t0
