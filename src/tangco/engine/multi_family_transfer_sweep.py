"""Multi-family joint transfer: one GNN on mixed synthetic train graphs.

Legacy mode: 4 families × r01–r08 under ``common_config``.
Curated mode: train-64 + val-8 under ``curated_64/{train,validation}``,
eval on ``common_config`` r09–r10 (+ ClusPowL).
"""

from __future__ import annotations

import json
import socket
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .allocation import make_base_logits
from .baseline_sweep import (
    curve_to_serialisable,
    load_manifest,
    p_grid_from_manifest,
)
from .cascade import _simulate_cascade_csr
from .csr import neighbors_to_csr
from .eval_methods import evaluate_all_methods
from .gnn_sweep import cuda_device_name, resolve_device, training_settings
from .graphs import compute_node_features
from .policy import build_graph_wiring
from .synthetic_graphs import discover_graph_jobs
from .training import (
    allocate_from_policy,
    train_gnn_reinforce_transfer,
    write_train_metrics_csv,
)
from .transfer_sweep import _load_realization


@dataclass(frozen=True)
class MultiFamilyJob:
    anchor: str
    train_seed: int

    @property
    def job_key(self) -> str:
        return f"mixed:{self.anchor}:seed{self.train_seed:02d}"

    def output_parts(self) -> tuple[str, ...]:
        return (
            f"anchor_{self.anchor}",
            f"train_seed_{self.train_seed:02d}",
        )


def is_curated_multi_family(manifest: dict[str, Any]) -> bool:
    graphs = manifest.get("graphs", {})
    return bool(graphs.get("train_manifest") and graphs.get("val_manifest"))


def multi_family_split(manifest: dict[str, Any]) -> dict[str, Any]:
    split = manifest.get("split", {})
    graphs = manifest.get("graphs", {})
    if is_curated_multi_family(manifest):
        test_families = list(
            graphs.get(
                "test_families",
                split.get(
                    "test_families",
                    [
                        "er",
                        "powerlaw_cm",
                        "core_periphery_dcsbm",
                        "random_geometric",
                        "clustered_powerlaw_cm",
                    ],
                ),
            )
        )
        test_ids = [int(r) for r in graphs.get("test_realizations", split.get("test_realizations", [9, 10]))]
        return {
            "mode": "curated",
            "train_families": [],
            "test_families": test_families,
            "train_ids": [],
            "test_ids": test_ids,
            "val_realizations": {},
        }

    train_families = list(
        split.get(
            "train_families",
            ["er", "powerlaw_cm", "core_periphery_dcsbm", "random_geometric"],
        )
    )
    test_families = list(
        split.get(
            "test_families",
            train_families + ["clustered_powerlaw_cm"],
        )
    )
    train_ids = [int(r) for r in split.get("train_realizations", list(range(1, 9)))]
    test_ids = [int(r) for r in split.get("test_realizations", [9, 10])]
    val_map = split.get("val_realizations", {})
    if not val_map:
        val_map = {fam: train_ids[0] for fam in train_families}
    val_realizations = {str(k): int(v) for k, v in val_map.items()}

    if not train_families or not train_ids or not test_ids:
        raise ValueError("split.train_families / train_realizations / test_realizations required")
    overlap = set(train_ids) & set(test_ids)
    if overlap:
        raise ValueError(f"train/test realization overlap: {sorted(overlap)}")
    return {
        "mode": "legacy",
        "train_families": train_families,
        "test_families": test_families,
        "train_ids": train_ids,
        "test_ids": test_ids,
        "val_realizations": val_realizations,
    }


def expand_multi_family_jobs(manifest: dict[str, Any]) -> list[MultiFamilyJob]:
    training = manifest.get("training", {})
    anchors = list(training.get("anchors", ["uniform", "lrfsa"]))
    train_seeds = [int(s) for s in training.get("train_seeds", [0])]
    return [
        MultiFamilyJob(anchor=anchor, train_seed=seed)
        for anchor in anchors
        for seed in train_seeds
    ]


def parse_multi_family_only_filter(specs: list[str]) -> list[tuple[str | None, int | None]]:
    """
    Parse ``--only`` for multi-family jobs.

    Forms:
      - ``seed00`` / ``seed0``     → that train_seed, both anchors
      - ``uniform`` / ``lrfsa``    → that anchor, all seeds
      - ``uniform:seed00``         → that anchor × seed
    """
    parsed: list[tuple[str | None, int | None]] = []
    for spec in specs:
        parts = spec.split(":")
        if len(parts) == 1:
            token = parts[0]
            if token in {"uniform", "lrfsa"}:
                parsed.append((token, None))
            elif token.startswith("seed"):
                parsed.append((None, int(token.replace("seed", "", 1))))
            else:
                raise ValueError(
                    f"Invalid --only {spec!r}; expected seedNN, uniform, lrfsa, or uniform:seedNN"
                )
        elif len(parts) == 2:
            anchor, seed_tok = parts
            if anchor not in {"uniform", "lrfsa"}:
                raise ValueError(f"Invalid anchor in --only {spec!r}")
            if not seed_tok.startswith("seed"):
                raise ValueError(f"Invalid seed token in --only {spec!r}")
            parsed.append((anchor, int(seed_tok.replace("seed", "", 1))))
        else:
            raise ValueError(f"Invalid --only value {spec!r}")
    return parsed


def multi_family_job_matches_only(
    job: MultiFamilyJob, only_specs: list[tuple[str | None, int | None]]
) -> bool:
    for anchor, seed in only_specs:
        if anchor is not None and job.anchor != anchor:
            continue
        if seed is not None and job.train_seed != seed:
            continue
        return True
    return False


def result_dir(results_root: Path, job: MultiFamilyJob) -> Path:
    return results_root.joinpath(*job.output_parts())


def result_path(results_root: Path, job: MultiFamilyJob) -> Path:
    return result_dir(results_root, job) / "result.json"


def run_meta_path(results_root: Path, job: MultiFamilyJob) -> Path:
    return result_dir(results_root, job) / "run_meta.json"


def checkpoint_path(results_root: Path, job: MultiFamilyJob) -> Path:
    return result_dir(results_root, job) / "checkpoint.pt"


def train_metrics_path(results_root: Path, job: MultiFamilyJob) -> Path:
    return result_dir(results_root, job) / "train_metrics.csv"


def allocation_path(
    results_root: Path, job: MultiFamilyJob, family: str, realization_id: int
) -> Path:
    return result_dir(results_root, job) / f"best_S_{family}_r{realization_id:02d}.npy"


def _edgelist_index_multi(
    project_root: Path, manifest: dict[str, Any], families: list[str], realizations: list[int]
) -> dict[tuple[str, int], Path]:
    graphs_cfg = manifest["graphs"]
    root_key = "test_root" if "test_root" in graphs_cfg else "root"
    graphs_root = project_root / graphs_cfg[root_key]
    jobs = discover_graph_jobs(
        graphs_root,
        families=families,
        realizations=sorted(set(int(r) for r in realizations)),
        family_globs=graphs_cfg.get("family_globs"),
    )
    return {(j.family, j.realization_id): j.edgelist_path for j in jobs}


def _load_curated_inventory(
    project_root: Path, manifest_rel: str, graphs_root_rel: str
) -> list[dict[str, Any]]:
    inv = load_manifest(project_root / manifest_rel)
    root = project_root / graphs_root_rel
    entries: list[dict[str, Any]] = []
    for job in inv["jobs"]:
        graph_id = str(job["graph_id"])
        family = str(job["family"])
        path = root / family / f"{graph_id}.edgelist"
        if not path.is_file():
            raise FileNotFoundError(f"Missing curated edgelist: {path}")
        entries.append(
            {
                "graph_id": graph_id,
                "family": family,
                "realization_id": int(job.get("realization_id", 0)),
                "seed_key": int(job.get("seed_key", 0)),
                "edgelist_path": path,
                "role": str(job.get("role", inv.get("role", "train"))),
            }
        )
    return entries


def _serialize_method_cell(res: dict[str, Any]) -> dict[str, Any]:
    return {
        "auc": float(res["auc"]),
        "p_star": float(res["p_star"]) if res["p_star"] is not None else None,
        "curve": curve_to_serialisable(res["curve"]),
        "mean_rounds": curve_to_serialisable(res.get("mean_rounds", {})),
        "mean_late_frac": curve_to_serialisable(res.get("mean_late_frac", {})),
    }


def _training_from_manifest(
    manifest: dict[str, Any], overrides: dict[str, Any] | None
) -> tuple[dict[str, Any], int]:
    overrides = overrides or {}
    training = training_settings(
        manifest,
        iters_override=overrides.get("iters"),
        k_train_override=overrides.get("k_train"),
        k_eval_override=overrides.get("k_eval"),
        batch_size_override=overrides.get("batch_size"),
        device_override=overrides.get("device"),
    )
    if "early_stop_patience" in manifest.get("training", {}):
        training["early_stop_patience"] = int(manifest["training"]["early_stop_patience"])
    if overrides.get("early_stop_patience") is not None:
        training["early_stop_patience"] = int(overrides["early_stop_patience"])
    val_every = int(
        overrides.get(
            "val_every",
            manifest.get("training", {}).get("val_every", 10),
        )
    )
    return training, val_every


def run_single_multi_family_job(
    job: MultiFamilyJob,
    manifest: dict[str, Any],
    project_root: Path,
    results_root: Path,
    *,
    edgelist_by_key: dict[tuple[str, int], Path] | None = None,
    training_overrides: dict[str, Any] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    if is_curated_multi_family(manifest):
        return _run_curated_multi_family_job(
            job,
            manifest,
            project_root,
            results_root,
            training_overrides=training_overrides,
            verbose=verbose,
        )
    return _run_legacy_multi_family_job(
        job,
        manifest,
        project_root,
        results_root,
        edgelist_by_key=edgelist_by_key,
        training_overrides=training_overrides,
        verbose=verbose,
    )


def _run_curated_multi_family_job(
    job: MultiFamilyJob,
    manifest: dict[str, Any],
    project_root: Path,
    results_root: Path,
    *,
    training_overrides: dict[str, Any] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    condition = manifest["condition"]
    eval_cfg = manifest["eval"]
    graphs_cfg = manifest["graphs"]
    split = multi_family_split(manifest)
    test_families = split["test_families"]
    test_ids = split["test_ids"]
    training, val_every = _training_from_manifest(manifest, training_overrides)

    p_grid_eval = p_grid_from_manifest(eval_cfg)
    attack_seed = int(eval_cfg.get("attack_seed", 999))
    budget_ratio = float(condition["budget_ratio"])

    train_entries = _load_curated_inventory(
        project_root, graphs_cfg["train_manifest"], graphs_cfg["train_root"]
    )
    val_entries = _load_curated_inventory(
        project_root, graphs_cfg["val_manifest"], graphs_cfg["val_root"]
    )
    test_index = _edgelist_index_multi(project_root, manifest, test_families, test_ids)

    loaded_by_pack: dict[str, dict[str, Any]] = {}
    graph_pack: list[dict[str, Any]] = []
    for i, entry in enumerate(train_entries + val_entries):
        g = _load_realization(
            family=entry["family"],
            realization_id=entry["realization_id"],
            edgelist_path=entry["edgelist_path"],
            manifest=manifest,
            anchor=job.anchor,
            load_seed=int(entry["seed_key"]),
        )
        pack_id = entry["graph_id"]
        loaded_by_pack[pack_id] = g
        graph_pack.append(
            dict(
                family=entry["family"],
                pack_id=pack_id,
                realization_id=entry["realization_id"],
                neighbors=g["neighbors"],
                L0=g["L0"],
                S_base=g["S_base"],
                p_grid_train=g["p_grid_train"],
            )
        )

    val_pack_ids = [e["graph_id"] for e in val_entries]
    test_loaded: dict[tuple[str, int], dict[str, Any]] = {}
    for family in test_families:
        for rid in test_ids:
            key = (family, rid)
            if key not in test_index:
                raise FileNotFoundError(f"Missing test edgelist for {family} r{rid:02d}")
            test_loaded[key] = _load_realization(
                family=family,
                realization_id=rid,
                edgelist_path=test_index[key],
                manifest=manifest,
                anchor=job.anchor,
            )

    g0 = loaded_by_pack[train_entries[0]["graph_id"]]
    if verbose:
        print(
            f"  curated-mixed  anchor={job.anchor}  train_seed={job.train_seed}  "
            f"device={training['device']}  n_train={len(train_entries)}  "
            f"n_val={len(val_entries)}  test={test_families}×{test_ids}"
        )
        if training["device"] == "cuda":
            print(f"  GPU: {cuda_device_name()}")
        print("  Warming up Numba cascade kernel ...")
    indptr, indices = neighbors_to_csr(g0["neighbors"])
    _ = _simulate_cascade_csr(
        indptr, indices, g0["L0"], np.zeros_like(g0["L0"]), np.zeros(g0["n_nodes"], dtype=np.bool_)
    )

    out_dir = result_dir(results_root, job)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = checkpoint_path(results_root, job)

    torch.manual_seed(job.train_seed)
    t0 = time.perf_counter()
    policy, logs, _best_state = train_gnn_reinforce_transfer(
        graph_pack,
        budget_ratio,
        val_pack_ids=val_pack_ids,
        exclude_val_from_schedule=True,
        K_train=int(training["k_train"]),
        train_seed=job.train_seed,
        iters=int(training["iters"]),
        batch_size=int(training["batch_size"]),
        hidden=int(training["hidden"]),
        mp_layers=int(training["mp_layers"]),
        lr=float(training["lr"]),
        device=training["device"],
        val_every=val_every,
        early_stop_patience=int(training["early_stop_patience"]),
        checkpoint_path=str(ckpt),
        checkpoint_every=int(training["checkpoint_every"]),
        extended_features=bool(training["extended_features"]),
        verbose=not verbose,
        show_progress=verbose,
        progress_desc=f"{job.job_key} train",
    )
    train_seconds = time.perf_counter() - t0
    write_train_metrics_csv(train_metrics_path(results_root, job), logs)

    device = training["device"]
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    dev = torch.device(device)
    policy = policy.to(dev)

    def _alloc_for(g: dict[str, Any]) -> np.ndarray:
        x_np = compute_node_features(
            g["neighbors"], g["L0"], extended=bool(training["extended_features"])
        )
        src, dst, inv_deg = build_graph_wiring(g["neighbors"])
        x = torch.from_numpy(x_np).to(dev)
        base_logits = make_base_logits(g["S_base"], g["budget_B"], 1.0, dev)
        return allocate_from_policy(
            policy,
            x,
            src.to(dev),
            dst.to(dev),
            inv_deg.to(dev),
            base_logits,
            g["budget_B"],
            tau=1.0,
            sigma=0.0,
            device=str(dev),
        )

    if verbose:
        print(f"  Evaluating test families {test_families} × {test_ids} ...")

    t_eval = time.perf_counter()
    test_out: dict[str, Any] = {}
    family_mean_aucs: dict[str, float] = {}
    all_test_aucs: list[float] = []

    for family in test_families:
        fam_cells: dict[str, Any] = {}
        fam_aucs: list[float] = []
        for rid in test_ids:
            g = test_loaded[(family, rid)]
            S = _alloc_for(g)
            np.save(allocation_path(results_root, job, family, rid), S)
            s_methods = {**g["baselines"], "learned_gnn": S}
            results = evaluate_all_methods(
                g["neighbors"],
                g["L0"],
                g["budget_B"],
                s_methods,
                p_grid_eval=p_grid_eval,
                K_eval=int(training["k_eval"]),
                seed=attack_seed,
                record_cascade_stats=True,
                verbose=not verbose,
                show_progress=verbose,
                progress_desc=f"{job.job_key} {family} r{rid:02d}",
            )
            cell = {method: _serialize_method_cell(res) for method, res in results.items()}
            fam_cells[f"r{rid:02d}"] = cell
            fam_aucs.append(float(cell["learned_gnn"]["auc"]))
            all_test_aucs.append(float(cell["learned_gnn"]["auc"]))
        test_out[family] = fam_cells
        family_mean_aucs[family] = float(np.mean(fam_aucs)) if fam_aucs else float("nan")

    eval_seconds = time.perf_counter() - t_eval
    wall_seconds = time.perf_counter() - t0

    out = {
        "experiment": "multi_family_curated_transfer",
        "split": {
            "mode": "curated",
            "n_train": len(train_entries),
            "n_val": len(val_entries),
            "val_pack_ids": val_pack_ids,
            "exclude_val_from_schedule": True,
            "test_families": test_families,
            "test": test_ids,
            "train_manifest": graphs_cfg["train_manifest"],
            "val_manifest": graphs_cfg["val_manifest"],
            "test_root": graphs_cfg["test_root"],
        },
        "test": test_out,
        "test_mean_auc_by_family": family_mean_aucs,
        "test_mean_auc": float(np.mean(all_test_aucs)) if all_test_aucs else None,
    }

    meta = {
        "experiment": "multi_family_curated_transfer",
        "schedule": "permutation_cycle",
        "job_key": job.job_key,
        "anchor": job.anchor,
        "train_seed": job.train_seed,
        "split": out["split"],
        "hostname": socket.gethostname(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": wall_seconds,
        "train_seconds": train_seconds,
        "eval_seconds": eval_seconds,
        "condition": condition,
        "training": training,
        "val_every": val_every,
        "attack_seed": attack_seed,
        "k_eval": int(training["k_eval"]),
        "p_grid_eval": p_grid_eval.tolist(),
        "device": training["device"],
        "cuda_device": cuda_device_name(),
        "final_train_iter": logs[-1]["iter"] if logs else None,
        "best_val_auc": logs[-1].get("val_auc_best") if logs else None,
        "best_val_delta": logs[-1].get("val_delta_best") if logs else None,
        "train_metrics_file": "train_metrics.csv",
        "n_train_metric_rows": len(logs),
        "test_allocations": [
            f"best_S_{fam}_r{rid:02d}.npy"
            for fam in test_families
            for rid in test_ids
        ],
    }

    with result_path(results_root, job).open("w") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    with run_meta_path(results_root, job).open("w") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")

    if verbose:
        mean_auc = out["test_mean_auc"]
        print(f"  Done in {wall_seconds:.1f}s — test_mean_auc={mean_auc:.4f}")
        for fam, auc in family_mean_aucs.items():
            print(f"    {fam}: {auc:.4f}")
    return out


def _run_legacy_multi_family_job(
    job: MultiFamilyJob,
    manifest: dict[str, Any],
    project_root: Path,
    results_root: Path,
    *,
    edgelist_by_key: dict[tuple[str, int], Path] | None = None,
    training_overrides: dict[str, Any] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    condition = manifest["condition"]
    eval_cfg = manifest["eval"]
    split = multi_family_split(manifest)
    train_families = split["train_families"]
    test_families = split["test_families"]
    train_ids = split["train_ids"]
    test_ids = split["test_ids"]
    val_realizations = split["val_realizations"]
    training, val_every = _training_from_manifest(manifest, training_overrides)

    p_grid_eval = p_grid_from_manifest(eval_cfg)
    attack_seed = int(eval_cfg.get("attack_seed", 999))
    budget_ratio = float(condition["budget_ratio"])

    all_families = sorted(set(train_families) | set(test_families))
    all_ids = sorted(set(train_ids) | set(test_ids) | set(val_realizations.values()))
    if edgelist_by_key is None:
        edgelist_by_key = _edgelist_index_multi(project_root, manifest, all_families, all_ids)

    loaded: dict[tuple[str, int], dict[str, Any]] = {}
    for family in all_families:
        needed = set(test_ids) if family in test_families else set()
        if family in train_families:
            needed |= set(train_ids)
            needed.add(int(val_realizations.get(family, train_ids[0])))
        for rid in sorted(needed):
            key = (family, rid)
            if key not in edgelist_by_key:
                raise FileNotFoundError(f"Missing edgelist for {family} realization {rid:02d}")
            loaded[key] = _load_realization(
                family=family,
                realization_id=rid,
                edgelist_path=edgelist_by_key[key],
                manifest=manifest,
                anchor=job.anchor,
            )

    g0 = loaded[(train_families[0], train_ids[0])]
    if verbose:
        print(
            f"  mixed  anchor={job.anchor}  train_seed={job.train_seed}  "
            f"device={training['device']}  train_fams={train_families}  "
            f"train={train_ids}  test_fams={test_families}  test={test_ids}"
        )
        if training["device"] == "cuda":
            print(f"  GPU: {cuda_device_name()}")
        print("  Warming up Numba cascade kernel ...")
    indptr, indices = neighbors_to_csr(g0["neighbors"])
    _ = _simulate_cascade_csr(
        indptr, indices, g0["L0"], np.zeros_like(g0["L0"]), np.zeros(g0["n_nodes"], dtype=np.bool_)
    )

    graph_pack = []
    for family in train_families:
        for rid in train_ids:
            g = loaded[(family, rid)]
            graph_pack.append(
                dict(
                    family=family,
                    pack_id=f"{family}:{rid:02d}",
                    realization_id=rid,
                    neighbors=g["neighbors"],
                    L0=g["L0"],
                    S_base=g["S_base"],
                    p_grid_train=g["p_grid_train"],
                )
            )

    val_pack_ids = [
        f"{family}:{int(val_realizations[family]):02d}" for family in train_families
    ]

    out_dir = result_dir(results_root, job)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = checkpoint_path(results_root, job)

    torch.manual_seed(job.train_seed)
    t0 = time.perf_counter()
    policy, logs, _best_state = train_gnn_reinforce_transfer(
        graph_pack,
        budget_ratio,
        val_pack_ids=val_pack_ids,
        K_train=int(training["k_train"]),
        train_seed=job.train_seed,
        iters=int(training["iters"]),
        batch_size=int(training["batch_size"]),
        hidden=int(training["hidden"]),
        mp_layers=int(training["mp_layers"]),
        lr=float(training["lr"]),
        device=training["device"],
        val_every=val_every,
        early_stop_patience=int(training["early_stop_patience"]),
        checkpoint_path=str(ckpt),
        checkpoint_every=int(training["checkpoint_every"]),
        extended_features=bool(training["extended_features"]),
        verbose=not verbose,
        show_progress=verbose,
        progress_desc=f"{job.job_key} train",
    )
    train_seconds = time.perf_counter() - t0
    write_train_metrics_csv(train_metrics_path(results_root, job), logs)

    device = training["device"]
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    dev = torch.device(device)
    policy = policy.to(dev)

    def _alloc_for(family: str, rid: int) -> np.ndarray:
        g = loaded[(family, rid)]
        x_np = compute_node_features(
            g["neighbors"], g["L0"], extended=bool(training["extended_features"])
        )
        src, dst, inv_deg = build_graph_wiring(g["neighbors"])
        x = torch.from_numpy(x_np).to(dev)
        base_logits = make_base_logits(g["S_base"], g["budget_B"], 1.0, dev)
        return allocate_from_policy(
            policy,
            x,
            src.to(dev),
            dst.to(dev),
            inv_deg.to(dev),
            base_logits,
            g["budget_B"],
            tau=1.0,
            sigma=0.0,
            device=str(dev),
        )

    if verbose:
        print(f"  Evaluating test families {test_families} × {test_ids} ...")

    t_eval = time.perf_counter()
    test_out: dict[str, Any] = {}
    family_mean_aucs: dict[str, float] = {}
    all_test_aucs: list[float] = []

    for family in test_families:
        fam_cells: dict[str, Any] = {}
        fam_aucs: list[float] = []
        for rid in test_ids:
            S = _alloc_for(family, rid)
            np.save(allocation_path(results_root, job, family, rid), S)
            g = loaded[(family, rid)]
            s_methods = {**g["baselines"], "learned_gnn": S}
            results = evaluate_all_methods(
                g["neighbors"],
                g["L0"],
                g["budget_B"],
                s_methods,
                p_grid_eval=p_grid_eval,
                K_eval=int(training["k_eval"]),
                seed=attack_seed,
                record_cascade_stats=True,
                verbose=not verbose,
                show_progress=verbose,
                progress_desc=f"{job.job_key} {family} r{rid:02d}",
            )
            cell = {method: _serialize_method_cell(res) for method, res in results.items()}
            fam_cells[f"r{rid:02d}"] = cell
            fam_aucs.append(float(cell["learned_gnn"]["auc"]))
            all_test_aucs.append(float(cell["learned_gnn"]["auc"]))
        test_out[family] = fam_cells
        family_mean_aucs[family] = float(np.mean(fam_aucs)) if fam_aucs else float("nan")

    eval_seconds = time.perf_counter() - t_eval
    wall_seconds = time.perf_counter() - t0

    out = {
        "experiment": "multi_family_transfer",
        "split": {
            "train_families": train_families,
            "test_families": test_families,
            "train": train_ids,
            "test": test_ids,
            "val_pack_ids": val_pack_ids,
        },
        "test": test_out,
        "test_mean_auc_by_family": family_mean_aucs,
        "test_mean_auc": float(np.mean(all_test_aucs)) if all_test_aucs else None,
    }

    meta = {
        "experiment": "multi_family_transfer",
        "schedule": "permutation_cycle",
        "job_key": job.job_key,
        "anchor": job.anchor,
        "train_seed": job.train_seed,
        "split": out["split"],
        "hostname": socket.gethostname(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": wall_seconds,
        "train_seconds": train_seconds,
        "eval_seconds": eval_seconds,
        "condition": condition,
        "training": training,
        "val_every": val_every,
        "attack_seed": attack_seed,
        "k_eval": int(training["k_eval"]),
        "p_grid_eval": p_grid_eval.tolist(),
        "device": training["device"],
        "cuda_device": cuda_device_name(),
        "final_train_iter": logs[-1]["iter"] if logs else None,
        "best_val_auc": logs[-1].get("val_auc_best") if logs else None,
        "best_val_delta": logs[-1].get("val_delta_best") if logs else None,
        "train_metrics_file": "train_metrics.csv",
        "n_train_metric_rows": len(logs),
        "test_allocations": [
            f"best_S_{fam}_r{rid:02d}.npy"
            for fam in test_families
            for rid in test_ids
        ],
    }

    with result_path(results_root, job).open("w") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    with run_meta_path(results_root, job).open("w") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")

    if verbose:
        mean_auc = out["test_mean_auc"]
        print(f"  Done in {wall_seconds:.1f}s — test_mean_auc={mean_auc:.4f}")
        for fam, auc in family_mean_aucs.items():
            print(f"    {fam}: {auc:.4f}")
    return out


def run_multi_family_manifest(
    manifest_path: Path,
    project_root: Path,
    results_root: Path,
    *,
    skip_existing: bool = False,
    only: list[str] | None = None,
    anchors_filter: list[str] | None = None,
    training_overrides: dict[str, Any] | None = None,
    dry_run: bool = False,
    verbose: bool = True,
) -> list[MultiFamilyJob]:
    manifest = load_manifest(manifest_path)
    jobs = expand_multi_family_jobs(manifest)

    if anchors_filter:
        allowed = set(anchors_filter)
        jobs = [j for j in jobs if j.anchor in allowed]
        if not jobs:
            raise ValueError(f"No jobs matched --anchors {anchors_filter}")

    if only:
        only_specs = parse_multi_family_only_filter(only)
        jobs = [j for j in jobs if multi_family_job_matches_only(j, only_specs)]
        if not jobs:
            raise ValueError(f"No jobs matched --only {only}")

    split = multi_family_split(manifest)
    curated = is_curated_multi_family(manifest)
    if verbose:
        print(f"Manifest: {manifest_path}")
        print(f"Project root: {project_root.resolve()}")
        print(f"Results root: {results_root.resolve()}")
        if curated:
            print(
                "Experiment: multi_family_curated_transfer  "
                f"test={split['test_families']}×{split['test_ids']}"
            )
        else:
            print(
                f"Experiment: multi_family_transfer  "
                f"train={split['train_families']}×{split['train_ids']}  "
                f"test={split['test_families']}×{split['test_ids']}"
            )
        print(f"Jobs: {len(jobs)}")
        device = resolve_device(manifest.get("training", {}))
        print(f"Device: {device}" + (f" ({cuda_device_name()})" if device == "cuda" else ""))

    edgelist_by_key: dict[tuple[str, int], Path] | None = None
    if not curated:
        all_families = sorted(set(split["train_families"]) | set(split["test_families"]))
        all_ids = sorted(
            set(split["train_ids"])
            | set(split["test_ids"])
            | set(split["val_realizations"].values())
        )
        edgelist_by_key = _edgelist_index_multi(project_root, manifest, all_families, all_ids)

    ran: list[MultiFamilyJob] = []
    for i, job in enumerate(jobs, start=1):
        rpath = result_path(results_root, job)
        if skip_existing and rpath.exists():
            if verbose:
                print(f"[{i}/{len(jobs)}] SKIP {job.job_key} (exists)")
            continue

        if verbose:
            print(f"[{i}/{len(jobs)}] RUN  {job.job_key}")

        if dry_run:
            continue

        run_single_multi_family_job(
            job,
            manifest,
            project_root,
            results_root,
            edgelist_by_key=edgelist_by_key,
            training_overrides=training_overrides,
            verbose=verbose,
        )
        ran.append(job)

    if dry_run and verbose:
        print(f"Dry run: would execute {len(jobs)} jobs")
    return ran
