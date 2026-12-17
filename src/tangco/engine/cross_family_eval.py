"""Cross-family transfer eval: apply E3 within-family checkpoints to other families' test graphs."""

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
from .baseline_sweep import curve_to_serialisable, load_manifest, p_grid_from_manifest
from .eval_methods import evaluate_all_methods
from .gnn_sweep import cuda_device_name, resolve_device, training_settings
from .graphs import compute_node_features
from .policy import MessagePassingPolicy, build_graph_wiring
from .training import allocate_from_policy
from .transfer_sweep import (
    _edgelist_index,
    _load_realization,
    transfer_split,
)


HEURISTIC_METHODS = ("uniform", "lrfsa", "degree", "load")


@dataclass(frozen=True)
class CrossFamilyJob:
    source_family: str
    target_family: str
    anchor: str
    train_seed: int

    @property
    def job_key(self) -> str:
        return (
            f"{self.source_family}_to_{self.target_family}:"
            f"{self.anchor}:seed{self.train_seed:02d}"
        )

    def output_parts(self) -> tuple[str, ...]:
        return (
            f"{self.source_family}_to_{self.target_family}",
            f"anchor_{self.anchor}",
            f"train_seed_{self.train_seed:02d}",
        )

    def source_parts(self) -> tuple[str, ...]:
        return (
            self.source_family,
            f"anchor_{self.anchor}",
            f"train_seed_{self.train_seed:02d}",
        )


def expand_cross_family_jobs(manifest: dict[str, Any]) -> list[CrossFamilyJob]:
    training = manifest.get("training", {})
    anchors = list(training.get("anchors", ["uniform", "lrfsa"]))
    train_seeds = [int(s) for s in training.get("train_seeds", [0])]
    families = list(manifest["graphs"]["families"])
    jobs: list[CrossFamilyJob] = []
    for source in families:
        for target in families:
            if source == target:
                continue
            for anchor in anchors:
                for train_seed in train_seeds:
                    jobs.append(
                        CrossFamilyJob(
                            source_family=source,
                            target_family=target,
                            anchor=anchor,
                            train_seed=train_seed,
                        )
                    )
    return jobs


def result_dir(results_root: Path, job: CrossFamilyJob) -> Path:
    return results_root.joinpath(*job.output_parts())


def result_path(results_root: Path, job: CrossFamilyJob) -> Path:
    return result_dir(results_root, job) / "result.json"


def run_meta_path(results_root: Path, job: CrossFamilyJob) -> Path:
    return result_dir(results_root, job) / "run_meta.json"


def allocation_path(results_root: Path, job: CrossFamilyJob, realization_id: int) -> Path:
    return result_dir(results_root, job) / f"best_S_r{realization_id:02d}.npy"


def source_checkpoint_path(source_root: Path, job: CrossFamilyJob) -> Path:
    return source_root.joinpath(*job.source_parts()) / "checkpoint.pt"


def source_run_meta_path(source_root: Path, job: CrossFamilyJob) -> Path:
    return source_root.joinpath(*job.source_parts()) / "run_meta.json"


def load_source_policy(
    ckpt_path: Path,
    *,
    hidden: int,
    mp_layers: int,
    in_dim: int,
    device: str,
) -> MessagePassingPolicy:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("best_policy_state") or ckpt.get("policy")
    if state is None:
        raise KeyError(f"No policy state in {ckpt_path}")
    policy = MessagePassingPolicy(
        neighbors=None, in_dim=in_dim, hidden=hidden, layers=mp_layers
    )
    policy.load_state_dict(state)
    policy.eval()
    return policy.to(torch.device(device))


def _in_dim_from_extended(extended_features: bool) -> int:
    return 6 if extended_features else 2


def _heuristic_aucs_from_within(
    source_root: Path,
    target_family: str,
    anchor: str,
    train_seed: int,
    test_ids: list[int],
) -> dict[str, dict[str, Any]] | None:
    """Reuse target-family within-family test heuristics (same r09/r10 graphs)."""
    # Prefer any seed's within-family result for this target×anchor; seeds share
    # the same heuristic baselines (deterministic loads). Fall back across seeds.
    candidates = [
        source_root
        / target_family
        / f"anchor_{anchor}"
        / f"train_seed_{train_seed:02d}"
        / "result.json"
    ]
    for s in range(5):
        candidates.append(
            source_root
            / target_family
            / f"anchor_{anchor}"
            / f"train_seed_{s:02d}"
            / "result.json"
        )
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        return None
    with path.open() as fh:
        data = json.load(fh)
    test = data.get("test", {})
    out: dict[str, dict[str, Any]] = {}
    for rid in test_ids:
        key = f"r{rid:02d}"
        cell = test.get(key, {})
        heur_cell: dict[str, Any] = {}
        for method in HEURISTIC_METHODS:
            if method in cell:
                heur_cell[method] = {
                    "auc": float(cell[method]["auc"]),
                    "p_star": cell[method].get("p_star"),
                }
        out[key] = heur_cell
    return out


def run_single_cross_family_job(
    job: CrossFamilyJob,
    manifest: dict[str, Any],
    project_root: Path,
    results_root: Path,
    source_root: Path,
    *,
    edgelist_by_key: dict[tuple[str, int], Path] | None = None,
    device_override: str | None = None,
    k_eval_override: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    condition = manifest["condition"]
    eval_cfg = manifest["eval"]
    _, test_ids = transfer_split(manifest)
    training = training_settings(
        manifest,
        k_eval_override=k_eval_override,
        device_override=device_override,
    )
    device = training["device"]
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    training["device"] = device

    p_grid_eval = p_grid_from_manifest(eval_cfg)
    attack_seed = int(eval_cfg.get("attack_seed", 999))
    k_eval = int(training["k_eval"])
    extended = bool(training["extended_features"])
    hidden = int(training["hidden"])
    mp_layers = int(training["mp_layers"])
    in_dim = _in_dim_from_extended(extended)

    ckpt_path = source_checkpoint_path(source_root, job)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing source checkpoint: {ckpt_path}")

    src_meta_path = source_run_meta_path(source_root, job)
    if src_meta_path.is_file():
        with src_meta_path.open() as fh:
            src_meta = json.load(fh)
        src_train = src_meta.get("training", {})
        if "extended_features" in src_train:
            extended = bool(src_train["extended_features"])
            in_dim = _in_dim_from_extended(extended)
        if "hidden" in src_train:
            hidden = int(src_train["hidden"])
        if "mp_layers" in src_train:
            mp_layers = int(src_train["mp_layers"])

    if edgelist_by_key is None:
        edgelist_by_key = _edgelist_index(project_root, manifest)

    loaded: dict[int, dict[str, Any]] = {}
    for rid in test_ids:
        key = (job.target_family, rid)
        if key not in edgelist_by_key:
            raise FileNotFoundError(
                f"Missing edgelist for {job.target_family} realization {rid:02d}"
            )
        loaded[rid] = _load_realization(
            family=job.target_family,
            realization_id=rid,
            edgelist_path=edgelist_by_key[key],
            manifest=manifest,
            anchor=job.anchor,
        )

    if verbose:
        print(
            f"  source={job.source_family}  target={job.target_family}  "
            f"anchor={job.anchor}  train_seed={job.train_seed}  "
            f"device={device}  test={test_ids}"
        )
        if device == "cuda":
            print(f"  GPU: {cuda_device_name()}")

    out_dir = result_dir(results_root, job)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    policy = load_source_policy(
        ckpt_path,
        hidden=hidden,
        mp_layers=mp_layers,
        in_dim=in_dim,
        device=device,
    )
    load_seconds = time.perf_counter() - t0
    dev = torch.device(device)

    def _alloc_for(rid: int) -> np.ndarray:
        g = loaded[rid]
        x_np = compute_node_features(g["neighbors"], g["L0"], extended=extended)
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

    heur_by_rid = _heuristic_aucs_from_within(
        source_root, job.target_family, job.anchor, job.train_seed, test_ids
    )

    if verbose:
        print(f"  Evaluating learned_gnn on test {test_ids} ({job.target_family}) ...")

    t_eval = time.perf_counter()
    test_out: dict[str, Any] = {}
    test_aucs: list[float] = []
    for rid in test_ids:
        S = _alloc_for(rid)
        np.save(allocation_path(results_root, job, rid), S)
        # Eval only the transferred policy — heuristics reused from within-family
        results = evaluate_all_methods(
            loaded[rid]["neighbors"],
            loaded[rid]["L0"],
            loaded[rid]["budget_B"],
            {"learned_gnn": S},
            p_grid_eval=p_grid_eval,
            K_eval=k_eval,
            seed=attack_seed,
            record_cascade_stats=False,
            verbose=not verbose,
            show_progress=verbose,
            progress_desc=f"{job.job_key} r{rid:02d}",
        )
        cell: dict[str, Any] = {}
        for method, res in results.items():
            cell[method] = {
                "auc": float(res["auc"]),
                "p_star": float(res["p_star"]) if res["p_star"] is not None else None,
                "curve": curve_to_serialisable(res["curve"]),
            }
        if heur_by_rid and f"r{rid:02d}" in heur_by_rid:
            cell.update(heur_by_rid[f"r{rid:02d}"])
        key = f"r{rid:02d}"
        test_out[key] = cell
        test_aucs.append(float(cell["learned_gnn"]["auc"]))

    eval_seconds = time.perf_counter() - t_eval
    wall_seconds = time.perf_counter() - t0

    heur_means: list[float] = []
    for method in HEURISTIC_METHODS:
        vals = []
        for rid in test_ids:
            cell = test_out[f"r{rid:02d}"]
            if method in cell:
                vals.append(float(cell[method]["auc"]))
        if vals:
            heur_means.append(float(np.mean(vals)))
    best_heuristic_auc = float(max(heur_means)) if heur_means else None

    out = {
        "experiment": "cross_family_transfer",
        "source_family": job.source_family,
        "target_family": job.target_family,
        "split": {"test": test_ids},
        "test": test_out,
        "test_mean_auc": float(np.mean(test_aucs)) if test_aucs else None,
        "best_heuristic_auc": best_heuristic_auc,
    }

    meta = {
        "experiment": "cross_family_transfer",
        "job_key": job.job_key,
        "source_family": job.source_family,
        "target_family": job.target_family,
        "anchor": job.anchor,
        "train_seed": job.train_seed,
        "source_checkpoint": str(ckpt_path),
        "split": {"test": test_ids},
        "hostname": socket.gethostname(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": wall_seconds,
        "load_seconds": load_seconds,
        "eval_seconds": eval_seconds,
        "condition": condition,
        "training": {
            **training,
            "hidden": hidden,
            "mp_layers": mp_layers,
            "extended_features": extended,
            "device": device,
        },
        "attack_seed": attack_seed,
        "k_eval": k_eval,
        "p_grid_eval": p_grid_eval.tolist(),
        "device": device,
        "cuda_device": cuda_device_name(),
        "heuristics_from": "within_family_target",
        "test_allocations": [f"best_S_r{rid:02d}.npy" for rid in test_ids],
    }

    with result_path(results_root, job).open("w") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    with run_meta_path(results_root, job).open("w") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")

    if verbose:
        mean_auc = out["test_mean_auc"]
        heur_str = (
            f"{best_heuristic_auc:.4f}" if best_heuristic_auc is not None else "n/a"
        )
        print(
            f"  Done in {wall_seconds:.1f}s — test_mean_auc={mean_auc:.4f}  "
            f"best_heur={heur_str}"
        )
    return out


def _job_worker(payload: dict[str, Any]) -> str:
    """Picklable worker for ProcessPoolExecutor."""
    job = CrossFamilyJob(**payload["job"])
    run_single_cross_family_job(
        job,
        payload["manifest"],
        Path(payload["project_root"]),
        Path(payload["results_root"]),
        Path(payload["source_root"]),
        edgelist_by_key={
            (str(k[0]), int(k[1])): Path(v) for k, v in payload["edgelist_items"]
        },
        device_override=payload.get("device_override"),
        k_eval_override=payload.get("k_eval_override"),
        verbose=False,
    )
    return job.job_key


def run_cross_family_manifest(
    manifest_path: Path,
    project_root: Path,
    results_root: Path,
    source_root: Path,
    *,
    skip_existing: bool = False,
    sources: list[str] | None = None,
    targets: list[str] | None = None,
    anchors_filter: list[str] | None = None,
    train_seeds_filter: list[int] | None = None,
    device_override: str | None = None,
    k_eval_override: int | None = None,
    workers: int = 1,
    dry_run: bool = False,
    verbose: bool = True,
) -> list[CrossFamilyJob]:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    manifest = load_manifest(manifest_path)
    jobs = expand_cross_family_jobs(manifest)

    if sources:
        allowed = set(sources)
        jobs = [j for j in jobs if j.source_family in allowed]
    if targets:
        allowed = set(targets)
        jobs = [j for j in jobs if j.target_family in allowed]
    if anchors_filter:
        allowed = set(anchors_filter)
        jobs = [j for j in jobs if j.anchor in allowed]
    if train_seeds_filter is not None:
        allowed = set(train_seeds_filter)
        jobs = [j for j in jobs if j.train_seed in allowed]

    if not jobs:
        raise ValueError("No cross-family jobs matched the given filters")

    if verbose:
        _, test_ids = transfer_split(manifest)
        print(f"Manifest: {manifest_path}")
        print(f"Project root: {project_root.resolve()}")
        print(f"Source root:  {source_root.resolve()}")
        print(f"Results root: {results_root.resolve()}")
        print(f"Experiment: cross_family_transfer  test={test_ids}")
        print(f"Jobs: {len(jobs)}  workers={workers}")
        device = resolve_device(
            {"device": device_override} if device_override else manifest.get("training", {})
        )
        print(f"Device: {device}" + (f" ({cuda_device_name()})" if device == "cuda" else ""))

    edgelist_by_key = _edgelist_index(project_root, manifest)
    pending: list[CrossFamilyJob] = []
    for i, job in enumerate(jobs, start=1):
        rpath = result_path(results_root, job)
        if skip_existing and rpath.exists():
            if verbose:
                print(f"[{i}/{len(jobs)}] SKIP {job.job_key} (exists)")
            continue
        if dry_run:
            if verbose:
                print(f"[{i}/{len(jobs)}] RUN  {job.job_key}")
            continue
        pending.append(job)

    if dry_run:
        if verbose:
            print(f"Dry run: would execute {len(jobs)} jobs")
        return []

    ran: list[CrossFamilyJob] = []
    if workers <= 1:
        for i, job in enumerate(pending, start=1):
            if verbose:
                print(f"[{i}/{len(pending)}] RUN  {job.job_key}")
            run_single_cross_family_job(
                job,
                manifest,
                project_root,
                results_root,
                source_root,
                edgelist_by_key=edgelist_by_key,
                device_override=device_override,
                k_eval_override=k_eval_override,
                verbose=verbose,
            )
            ran.append(job)
        return ran

    edgelist_items = [
        ((fam, rid), str(path)) for (fam, rid), path in edgelist_by_key.items()
    ]
    payloads = [
        {
            "job": {
                "source_family": j.source_family,
                "target_family": j.target_family,
                "anchor": j.anchor,
                "train_seed": j.train_seed,
            },
            "manifest": manifest,
            "project_root": str(project_root),
            "results_root": str(results_root),
            "source_root": str(source_root),
            "edgelist_items": edgelist_items,
            "device_override": device_override,
            "k_eval_override": k_eval_override,
        }
        for j in pending
    ]
    if verbose:
        print(f"Dispatching {len(payloads)} jobs across {workers} workers ...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_job_worker, p): p["job"] for p in payloads}
        done = 0
        for fut in as_completed(futures):
            done += 1
            key = fut.result()
            if verbose:
                print(f"[{done}/{len(payloads)}] DONE {key}")
            jdict = futures[fut]
            ran.append(
                CrossFamilyJob(
                    source_family=jdict["source_family"],
                    target_family=jdict["target_family"],
                    anchor=jdict["anchor"],
                    train_seed=jdict["train_seed"],
                )
            )
    return ran
