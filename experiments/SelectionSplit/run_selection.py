"""Score saved allocations on a selection failure set, separate from reporting.

Selection uses attack seed 20261004, the same 101-point grid and the same
loads as the paper. Reporting AUCs are left where they are (attack seed 999).

The anchor floor, when requested, scores the anchor on the training
validation failure sets (val seed 456, 30 masks per point of the stored
training band) and records whether the saved checkpoint beat that anchor.
Phase 0, No-GNN, and CMA-ES leaves have that band. Transfer leaves do not;
pass them without --floor.

Nothing outside experiments/SelectionSplit/results is written.
"""

from __future__ import annotations

import _env  # noqa: F401  — thread caps and sys.path before numpy/numba

import argparse
import json
import os
import re
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from tangco.engine.attacks import precompute_attacks
from tangco.engine.baselines import baseline_allocations
from tangco.engine.cascade import _simulate_cascade_csr
from tangco.engine.csr import neighbors_to_csr
from tangco.engine.evaluation import estimate_auc
from tangco.engine.experiment import build_graph
from tangco.engine.graphs import load_edgelist_graph, sample_loads

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
SELECTION_SEED = 20261004
K_EVAL = 100
VAL_SEED = 456
K_VAL = 30
HEURISTICS = ("uniform", "degree", "load", "lrfsa")
PAPER_FAMILIES = {
    "er",
    "powerlaw_cm",
    "clustered_powerlaw_cm",
    "core_periphery_dcsbm",
    "random_geometric",
    "us_power",
    "oregon_as",
    "chicago_road",
    "openflights",
    "rocketfuel_as1221",
}

_SEED_RE = re.compile(r"train_seed_(\d+)$")
_NPY_RE = re.compile(r"best_S(?:_r(\d+))?\.npy$")


def _read_json(path: Path) -> dict:
    with path.open() as fh:
        return json.load(fh)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def _budget_tag(ratio: float) -> str:
    if abs(ratio - 0.5) < 1e-6:
        return "B05"
    if abs(ratio - 0.75) < 1e-6:
        return "B075"
    if abs(ratio - 1.0) < 1e-6:
        return "B1"
    text = f"{ratio:.4f}".rstrip("0").rstrip(".").replace(".", "")
    return f"B{text}"


def _remap(path_str: str | None) -> Path | None:
    if not path_str:
        return None
    path = Path(path_str)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _synthetic_edgelist(family: str, realization: int) -> Path:
    fam_dir = PROJECT_ROOT / "data" / "synthetic" / "common_config" / family
    matches = sorted(fam_dir.glob(f"*realization_{realization:02d}.edgelist"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"{fam_dir} has {len(matches)} edgelists for realization {realization:02d}"
        )
    return matches[0]


def _load_graph(meta: dict, realization: int | None) -> tuple[list, int, list]:
    family = str(meta.get("target_family") or meta.get("family"))
    if realization is not None:
        return load_edgelist_graph(_synthetic_edgelist(family, realization))
    path = _remap(meta.get("edgelist_path") or meta.get("graph_path"))
    if path is None:
        raise FileNotFoundError("run_meta has no graph path")
    if path.suffix == ".edgelist":
        return load_edgelist_graph(path)
    if path.name == "power.gml" or family == "us_power":
        return build_graph({"graph_type": "western_us_power"}, PROJECT_ROOT / "data")
    if family == "oregon_as" or "oregon" in path.name:
        return build_graph({"graph_type": "oregon_as"}, PROJECT_ROOT / "data")
    raise FileNotFoundError(f"No loader for {family} at {path}")


def _phase0_load_seed(load_dist: str, budget_ratio: float, family: str, realization: int) -> int:
    tag = _budget_tag(budget_ratio)
    meta_path = (
        PROJECT_ROOT
        / "results"
        / f"gnn_{load_dist}_{tag}"
        / family
        / f"realization_{realization:02d}"
        / "anchor_uniform"
        / "train_seed_00"
        / "run_meta.json"
    )
    if meta_path.is_file():
        return int(_read_json(meta_path)["load_seed"])
    return 1000 + realization


def _discover(stored_root: Path) -> tuple[list[dict], int]:
    """Group allocations that share a graph. Returns (cells, n_skipped_nonpaper)."""
    grouped: dict[tuple[str, int | None], dict] = {}
    skipped = 0
    if not stored_root.is_dir():
        raise FileNotFoundError(stored_root)
    for npy in sorted(stored_root.rglob("best_S*.npy")):
        name = _NPY_RE.fullmatch(npy.name)
        seed_m = _SEED_RE.fullmatch(npy.parent.name)
        anchor_dir = npy.parent.parent.name
        if name is None or seed_m is None or not anchor_dir.startswith("anchor_"):
            continue
        meta_path = npy.parent / "run_meta.json"
        if not meta_path.is_file():
            continue
        meta = _read_json(meta_path)
        tag = int(name.group(1)) if name.group(1) else None
        family = str(meta.get("target_family") or meta.get("family") or "")
        if family not in PAPER_FAMILIES:
            skipped += 1
            continue
        cell_dir = npy.parent.parent.parent
        key = (str(cell_dir.relative_to(stored_root)), tag)
        cell = grouped.get(key)
        if cell is None:
            cell = {
                "rel": Path(key[0]),
                "tag": tag,
                "family": family,
                "meta": meta,
                "allocs": [],
            }
            grouped[key] = cell
        cell["allocs"].append(
            {
                "anchor": anchor_dir.replace("anchor_", "", 1),
                "train_seed": int(seed_m.group(1)),
                "path": npy,
                "meta": meta,
            }
        )
    cells = list(grouped.values())
    cells.sort(key=lambda c: (0 if c["tag"] is None and "realization_" not in str(c["rel"]) else 1, str(c["rel"]), c["tag"] or -1))
    return cells, skipped


def _output_path(results_root: Path, stored_root: Path, cell: dict) -> Path:
    rel_root = stored_root
    try:
        rel_root = stored_root.relative_to(PROJECT_ROOT)
    except ValueError:
        rel_root = Path(stored_root.name)
    rel = cell["rel"]
    if cell["tag"] is not None:
        rel = rel / f"r{cell['tag']:02d}"
    return results_root / rel_root / rel / "cell.json"


def _score(neighbors, l0, methods: dict[str, np.ndarray], p_grid, k: int, seed: int) -> dict[str, float]:
    attacks = precompute_attacks(len(neighbors), p_grid, k, seed=seed)
    out: dict[str, float] = {}
    for name, alloc in methods.items():
        auc, _curve = estimate_auc(neighbors, l0, alloc, p_grid, attacks_by_p=attacks)
        out[name] = float(auc)
    return out


def _p_grid_from_meta(meta: dict) -> np.ndarray:
    grid = meta.get("p_grid_eval")
    if grid:
        return np.asarray(grid, dtype=np.float64)
    return np.linspace(0.0, 0.5, 101)


def _run_cell(cell: dict, *, do_floor: bool) -> dict:
    meta = cell["meta"]
    condition = meta["condition"]
    load_dist = str(condition["load_dist"])
    budget_ratio = float(condition["budget_ratio"])
    load_mean = float(condition.get("load_mean", 250.0))
    realization = cell["tag"]
    if realization is None:
        load_seed = int(meta["load_seed"])
    else:
        load_seed = _phase0_load_seed(load_dist, budget_ratio, cell["family"], realization)

    neighbors, n, edges = _load_graph(meta, realization)
    l0 = sample_loads(n, dist=load_dist, mean=load_mean, seed=load_seed)
    budget = budget_ratio * float(l0.sum())
    methods = dict(baseline_allocations(neighbors, l0, budget))

    missing = []
    for alloc in cell["allocs"]:
        vec = np.load(alloc["path"])
        key = f"{alloc['anchor']}_s{alloc['train_seed']:02d}"
        if vec.shape[0] != n:
            missing.append(f"{key}: length {vec.shape[0]} != {n}")
            continue
        methods[key] = np.asarray(vec, dtype=np.float64)

    p_grid = _p_grid_from_meta(meta)
    selection = _score(neighbors, l0, methods, p_grid, K_EVAL, SELECTION_SEED)

    floor_rows = None
    if do_floor and realization is None:
        floor_rows = []
        cache: dict[tuple, float] = {}
        anchors = baseline_allocations(neighbors, l0, budget)
        for alloc in sorted(cell["allocs"], key=lambda a: (a["anchor"], a["train_seed"])):
            leaf_meta = alloc["meta"]
            band = leaf_meta.get("p_grid_train")
            best_val = leaf_meta.get("best_val_auc")
            row = {
                "anchor": alloc["anchor"],
                "train_seed": alloc["train_seed"],
                "best_val_auc": None if best_val is None else float(best_val),
                "anchor_val_auc": None,
                "keep_learned": None,
            }
            if not band or best_val is None or alloc["anchor"] not in anchors:
                row["note"] = "no stored validation band"
                floor_rows.append(row)
                continue
            p_band = np.asarray(band, dtype=np.float64)
            cache_key = (alloc["anchor"], tuple(np.round(p_band, 8)))
            if cache_key not in cache:
                cache[cache_key] = _score(
                    neighbors, l0, {alloc["anchor"]: anchors[alloc["anchor"]]}, p_band, K_VAL, VAL_SEED
                )[alloc["anchor"]]
            anchor_val = cache[cache_key]
            row["anchor_val_auc"] = anchor_val
            row["keep_learned"] = bool(float(best_val) > anchor_val)
            floor_rows.append(row)

    return {
        "family": cell["family"],
        "cell": str(cell["rel"]),
        "test_realization": realization,
        "load_dist": load_dist,
        "budget_ratio": budget_ratio,
        "load_seed": load_seed,
        "n_nodes": n,
        "n_edges": len(edges),
        "selection_attack_seed": SELECTION_SEED,
        "k_eval": K_EVAL,
        "p_grid_n": int(p_grid.size),
        "p_grid_first": float(p_grid[0]),
        "p_grid_last": float(p_grid[-1]),
        "selection_auc": selection,
        "missing": missing,
        "anchor_floor": floor_rows,
        "val_seed": VAL_SEED if floor_rows is not None else None,
        "k_val": K_VAL if floor_rows is not None else None,
        "hostname": socket.gethostname(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stored-root", action="append", required=True, type=Path)
    parser.add_argument("--results-root", type=Path, default=HERE / "results")
    parser.add_argument("--floor", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--discover-only", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    import numba

    numba.set_num_threads(int(os.environ["NUMBA_NUM_THREADS"]))
    print(
        f"threads={numba.get_num_threads()} floor={args.floor} "
        f"host={socket.gethostname()}",
        flush=True,
    )

    warmed = False
    n_done = 0
    n_skip = 0
    n_fail = 0
    t_all = time.perf_counter()
    for stored in args.stored_root:
        stored = stored if stored.is_absolute() else PROJECT_ROOT / stored
        cells, skipped = _discover(stored)
        print(
            f"{stored}: {len(cells)} paper cells, {skipped} non-paper allocations skipped",
            flush=True,
        )
        if args.discover_only:
            continue
        if args.limit:
            cells = cells[: args.limit]
        for i, cell in enumerate(cells, start=1):
            out_path = _output_path(args.results_root, stored, cell)
            label = str(cell["rel"]) + (f"/r{cell['tag']:02d}" if cell["tag"] is not None else "")
            if args.skip_existing and out_path.is_file():
                n_skip += 1
                print(f"[{i}/{len(cells)}] SKIP {label}", flush=True)
                continue
            print(f"[{i}/{len(cells)}] {label} ({len(cell['allocs'])} allocations)", flush=True)
            t0 = time.perf_counter()
            try:
                if not warmed:
                    neighbors, _n, _e = _load_graph(cell["meta"], cell["tag"])
                    indptr, indices = neighbors_to_csr(neighbors)
                    zeros = np.zeros(_n, dtype=np.float64)
                    _simulate_cascade_csr(indptr, indices, zeros, zeros, np.zeros(_n, dtype=np.bool_))
                    warmed = True
                    print("  numba kernel ready", flush=True)
                payload = _run_cell(cell, do_floor=args.floor)
                payload["seconds"] = round(time.perf_counter() - t0, 3)
                _write_json(out_path, payload)
                n_done += 1
                print(f"  wrote {out_path.name} in {payload['seconds']:.1f}s", flush=True)
            except Exception as exc:
                n_fail += 1
                print(f"  FAIL {label}: {type(exc).__name__}: {exc}", flush=True)
    print(
        f"done scored={n_done} skipped={n_skip} failed={n_fail} "
        f"elapsed={time.perf_counter() - t_all:.0f}s",
        flush=True,
    )
    if n_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
