"""Score saved rule allocations on the selection failure sets (attack seed 20261004).

    NUMBA_NUM_THREADS=16 python experiments/rq5_rule_discovery/select_rule.py --cells uniform_B050/er/realization_01 ...
    python experiments/rq5_rule_discovery/select_rule.py --list        # print every cell under results/

Same protocol as experiments/SelectionSplit (E2): the 101-point grid over p in
[0, 0.5], 100 failure sets per point, attack seed 20261004, the run's own graph
and load seed. For each cell (load, budget, network) every allocation (both
bands x 5 seeds) and the four heuristics are scored. The band is then chosen by
the higher seed mean on these scores, and the reported AUC stays the seed-999
eval_auc in result.json.

The rule needs no separate anchor floor: search.py starts at the band's initial
formula and keeps a new allocation only when it beats the incumbent on the
validation failure sets (seed 456), so the floor is already decided off the
reporting sets.

Check: one allocation per cell is re-scored on seed 999 and must reproduce its
stored eval_auc.

Writes results_selection/<cell>/cell.json. Existing files are skipped.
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
for path in (PROJECT_ROOT, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from tangco.engine.attacks import precompute_attacks
from tangco.engine.baselines import baseline_allocations
from tangco.engine.evaluation import estimate_auc
from tangco.engine.gnn_sweep import load_graph_for_job
from tangco.engine.graphs import sample_loads

from run import _graph_handle, expand_jobs, load_config

SELECTION_SEED = 20261004
REPORT_SEED = 999
K_EVAL = 100
P_GRID = np.linspace(0.0, 0.5, 101)
FORMULA = "additive_power"


def list_cells(results_root: Path) -> list[str]:
    cells = set()
    for res in results_root.glob(f"*_B*/**/{FORMULA}/band_*/train_seed_*/result.json"):
        cells.add(str(res.parents[3].relative_to(results_root)))
    return sorted(cells)


def score(neighbors, l0, methods: dict, seed: int) -> dict:
    attacks = precompute_attacks(len(neighbors), P_GRID, K_EVAL, seed=seed)
    return {k: float(estimate_auc(neighbors, l0, v, P_GRID, attacks_by_p=attacks)[0]) for k, v in methods.items()}


def run_cell(rel: str, results_root: Path, manifest: dict) -> dict:
    cell_dir = results_root / rel
    runs = sorted(cell_dir.glob(f"{FORMULA}/band_*/train_seed_*/result.json"))
    metas = [json.loads(p.read_text()) for p in runs]
    m0 = metas[0]
    load, ratio, family, real = m0["load"], float(m0["budget_ratio"]), m0["family"], m0["realization"]
    assert all((m["load"], float(m["budget_ratio"]), m["family"], m["realization"], m["load_seed"])
               == (load, ratio, family, real, m0["load_seed"]) for m in metas), f"{rel}: runs disagree"

    only = [family if real is None else f"{family}:{int(real)}"]
    job = expand_jobs(manifest, PROJECT_ROOT, load, ratio, FORMULA, "uniform", [0], only)[0]
    neighbors, n, _ = load_graph_for_job(_graph_handle(job), PROJECT_ROOT, PROJECT_ROOT / "data")
    l0 = sample_loads(n, dist=load, mean=float(manifest["condition"]["load_mean"]), seed=int(m0["load_seed"]))
    budget = ratio * float(l0.sum())
    assert abs(budget - float(m0["budget"])) < 1e-6 * budget, f"{rel}: budget mismatch"

    methods = dict(baseline_allocations(neighbors, l0, budget))
    stored = {}
    for path, meta in zip(runs, metas):
        key = f"{meta['band']}_s{int(meta['train_seed']):02d}"
        methods[key] = np.load(path.parent / "best_S.npy").astype(np.float64)
        stored[key] = float(meta["eval_auc"])

    selection = score(neighbors, l0, methods, SELECTION_SEED)
    check_key = sorted(stored)[0]
    check = score(neighbors, l0, {check_key: methods[check_key]}, REPORT_SEED)[check_key]
    if abs(check - stored[check_key]) > 1e-6:
        raise RuntimeError(f"{rel}: seed-999 rescore {check:.6f} != stored {stored[check_key]:.6f}")

    return {
        "cell": rel, "load": load, "budget_ratio": ratio, "family": family, "realization": real,
        "load_seed": m0["load_seed"], "n_nodes": n, "formula": FORMULA,
        "selection_attack_seed": SELECTION_SEED, "k_eval": K_EVAL, "p_grid_n": len(P_GRID),
        "selection_auc": selection, "report_auc": stored,
        "report_check": {"key": check_key, "rescored": check},
        "hostname": socket.gethostname(), "finished_at": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", type=Path, default=HERE / "results")
    ap.add_argument("--out-root", type=Path, default=HERE / "results_selection")
    ap.add_argument("--config", type=Path, default=HERE / "config.json")
    ap.add_argument("--cells", nargs="*", default=None)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    cells = args.cells or list_cells(args.results_root)
    if args.list:
        print("\n".join(cells))
        return
    manifest = load_config(args.config)
    n_fail = 0
    for i, rel in enumerate(cells, 1):
        out = args.out_root / rel / "cell.json"
        if out.is_file():
            print(f"[{i}/{len(cells)}] skip {rel}", flush=True)
            continue
        t0 = time.perf_counter()
        try:
            payload = run_cell(rel, args.results_root, manifest)
        except Exception as exc:  # keep going; report at the end
            n_fail += 1
            print(f"[{i}/{len(cells)}] FAIL {rel}: {type(exc).__name__}: {exc}", flush=True)
            continue
        payload["seconds"] = round(time.perf_counter() - t0, 1)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"[{i}/{len(cells)}] {rel} {payload['seconds']}s check ok", flush=True)
    print(f"SELECT_DONE failed={n_fail}", flush=True)
    if n_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
