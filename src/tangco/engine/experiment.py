"""Graph building, single-run training, smoke test, and batch experiment loop."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm

from .evaluation import auto_p_grid_train
from .baselines import baseline_allocations
from .cascade import _simulate_cascade_csr
from .config import ExperimentSettings
from .csr import neighbors_to_csr
from .eval_methods import evaluate_all_methods
from .graphs import build_neighbors, er_graph, sample_loads, scale_free_graph
from .progress import ExperimentTracker, format_duration
from .training import train_gnn_reinforce


def build_graph(cfg: dict, data_dir: Path) -> tuple[list, int, list]:
    """Return (neighbors, N, edges) for a config dict."""
    gt = cfg["graph_type"]
    if gt == "scale_free":
        edges = scale_free_graph(cfg["N"], m=cfg["m_attach"], seed=cfg["graph_seed"])
        N = cfg["N"]
    elif gt == "er":
        edges = er_graph(cfg["N"], cfg["avg_degree"], seed=cfg["graph_seed"])
        N = cfg["N"]
    elif gt == "western_us_power":
        if (data_dir / "real").is_dir(): data_dir = data_dir / "real"
        import networkx as nx

        gml_path = data_dir / "power.gml"
        if not gml_path.is_file():
            raise FileNotFoundError(f"Upload power.gml to {gml_path}")
        G = nx.read_gml(str(gml_path), label="id")
        G = nx.convert_node_labels_to_integers(G)
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        G = nx.convert_node_labels_to_integers(G)
        N = G.number_of_nodes()
        edges = list(G.edges())
    elif gt == "oregon_as":
        if (data_dir / "real").is_dir(): data_dir = data_dir / "real"
        import networkx as nx

        edge_path = data_dir / "oregon1_010331.txt"
        if not edge_path.is_file():
            raise FileNotFoundError(f"Upload oregon1_010331.txt to {edge_path}")
        G = nx.read_edgelist(str(edge_path), nodetype=int, comments="#")
        G = nx.convert_node_labels_to_integers(G)
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        G = nx.convert_node_labels_to_integers(G)
        N = G.number_of_nodes()
        edges = list(G.edges())
    elif gt == "edgelist":
        from .graphs import load_edgelist_graph

        edge_path = Path(cfg["path"]) if "path" in cfg else data_dir / cfg.get("filename", "")
        if not edge_path.is_file():
            raise FileNotFoundError(f"Edgelist not found: {edge_path}")
        return load_edgelist_graph(edge_path)
    else:
        raise ValueError(f"Unknown graph_type: {gt!r}")
    neighbors = build_neighbors(N, edges)
    return neighbors, N, edges


def results_path(results_root: Path, cfg_name: str, seed: int) -> Path:
    return results_root / cfg_name / f"seed_{seed:02d}" / "result.json"


def allocation_path(results_root: Path, cfg_name: str, seed: int) -> Path:
    return results_root / cfg_name / f"seed_{seed:02d}" / "best_S.npy"


def curve_to_serialisable(curve: dict) -> dict[str, float]:
    return {str(k): float(v) for k, v in curve.items()}


def run_one(
    cfg: dict,
    seed: int,
    neighbors: list,
    L0: np.ndarray,
    B: float,
    baselines: dict,
    p_grid_train: np.ndarray,
    settings: ExperimentSettings,
) -> tuple[dict, np.ndarray]:
    """Train one REINFORCE run and evaluate. Returns (result_dict, best_S)."""
    anchor_name = cfg.get("anchor", "lrfsa")
    S_base = baselines[anchor_name]

    checkpoint = settings.results_root / cfg["name"] / f"seed_{seed:02d}" / "checkpoint.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    run_label = f"{cfg['name']} s{seed:02d}"
    show = settings.show_progress

    best_S, _, _ = train_gnn_reinforce(
        neighbors=neighbors,
        L0=L0,
        budget_B=B,
        p_grid_train=p_grid_train,
        S_base=S_base,
        K_train=settings.k_train,
        iters=settings.iters,
        batch_size=settings.batch_size,
        device=settings.device,
        checkpoint_path=str(checkpoint),
        early_stop_patience=10,
        extended_features=settings.extended_features,
        verbose=not show,
        show_progress=show,
        progress_desc=f"{run_label} train",
        p_grid_refresh_every=50,
        train_seed=seed,
    )

    S_methods = {**baselines, "learned_gnn": best_S}
    if show:
        tqdm.write(f"  {run_label}: evaluating {len(S_methods)} methods ...")

    results = evaluate_all_methods(
        neighbors,
        L0,
        B,
        S_methods,
        p_grid_eval=settings.p_grid_eval,
        K_eval=settings.k_eval,
        seed=999,
        record_cascade_stats=True,
        verbose=not show,
        show_progress=show,
        progress_desc=f"{run_label} eval",
    )

    out = {}
    for method, res in results.items():
        out[method] = {
            "auc": float(res["auc"]),
            "p_star": float(res["p_star"]) if res["p_star"] is not None else None,
            "curve": curve_to_serialisable(res["curve"]),
            "mean_rounds": curve_to_serialisable(res.get("mean_rounds", {})),
            "mean_late_frac": curve_to_serialisable(res.get("mean_late_frac", {})),
        }
    return out, best_S


def run_smoke_test(settings: ExperimentSettings | None = None) -> dict:
    """Quick end-to-end plumbing check on a tiny ER graph."""
    if settings is None:
        from .config import build_settings
        settings = build_settings("smoke")

    smoke_dir = settings.results_root / "_smoke_test"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    rpath = smoke_dir / "result.json"
    apath = smoke_dir / "best_S.npy"
    ckpt = smoke_dir / "checkpoint.pt"

    cfg = dict(
        name="smoke_er",
        graph_type="er",
        N=200,
        avg_degree=6.0,
        graph_seed=0,
        load_dist="uniform",
        load_mean=250.0,
        load_seed=1,
        budget_ratio=0.5,
        anchor="lrfsa",
    )
    print("=" * 60)
    print("Smoke test: building graph ...")
    N = cfg["N"]
    edges = er_graph(N, cfg["avg_degree"], seed=cfg["graph_seed"])
    neighbors = build_neighbors(N, edges)
    L0 = sample_loads(N, dist=cfg["load_dist"], mean=cfg["load_mean"], seed=cfg["load_seed"])
    B = cfg["budget_ratio"] * L0.sum()
    print(f"  N={N}  E={len(edges)}  B={B:.0f}")

    indptr, indices = neighbors_to_csr(neighbors)
    sv = float(_simulate_cascade_csr(indptr, indices, L0, np.zeros_like(L0), np.zeros(N, dtype=np.bool_)))
    print(f"  Cascade (no attack): survival={sv:.4f}")

    baselines = baseline_allocations(neighbors, L0, B)
    p_grid_train = np.linspace(0.0, 0.15, 9)
    p_grid_eval = np.linspace(0.0, 0.15, 7)
    S_base = baselines[cfg["anchor"]]

    torch.manual_seed(0)
    dev = settings.device if (torch.cuda.is_available() and settings.device == "cuda") else "cpu"
    print(f"  Training 1 REINFORCE iter on device={dev} ...")
    best_S, logs, _ = train_gnn_reinforce(
        neighbors=neighbors,
        L0=L0,
        budget_B=B,
        p_grid_train=p_grid_train,
        S_base=S_base,
        K_train=3,
        train_seed=0,
        iters=1,
        batch_size=2,
        hidden=32,
        mp_layers=2,
        lr=1e-3,
        device=dev,
        checkpoint_path=str(ckpt),
        checkpoint_every=1,
        val_every=1,
        early_stop_patience=0,
        extended_features=settings.extended_features,
        verbose=True,
    )
    print(f"  iter-1 reward_mean={logs[-1]['reward_mean']:.4f}")

    print("  Evaluating methods (K=3 attacks per p) ...")
    S_methods = {**baselines, "learned_gnn": best_S}
    results = evaluate_all_methods(
        neighbors,
        L0,
        B,
        S_methods,
        p_grid_eval=p_grid_eval,
        K_eval=3,
        seed=999,
        record_cascade_stats=True,
        verbose=True,
    )

    out = {}
    for method, res in results.items():
        out[method] = {
            "auc": float(res["auc"]),
            "p_star": float(res["p_star"]) if res["p_star"] is not None else None,
            "curve": curve_to_serialisable(res["curve"]),
            "mean_rounds": curve_to_serialisable(res.get("mean_rounds", {})),
            "mean_late_frac": curve_to_serialisable(res.get("mean_late_frac", {})),
        }

    with open(rpath, "w") as fh:
        json.dump(out, fh, indent=2)
    np.save(apath, best_S)
    loaded = json.loads(rpath.read_text())
    S_loaded = np.load(apath)
    assert set(loaded.keys()) == set(out.keys())
    assert S_loaded.shape == best_S.shape
    assert np.isfinite(S_loaded).all()
    assert ckpt.is_file()

    print("\n" + "=" * 60)
    print("SMOKE TEST PASSED")
    print(f"  Wrote {rpath}")
    print(f"  learned_gnn AUC={out['learned_gnn']['auc']:.4f}  lrfsa AUC={out['lrfsa']['auc']:.4f}")
    return out


def run_full_experiment(settings: ExperimentSettings) -> None:
    """Run all (config, seed) jobs in settings.configs."""
    if not settings.run_full_experiment:
        print(f"Skipping batch loop (RUN_PROFILE={settings.run_profile!r}).")
        return
    if not settings.configs:
        print("No configs available (check DATA_DIR for required graph files).")
        return

    pending_jobs = []
    for cfg in settings.configs:
        for seed in settings.train_seeds:
            if not results_path(settings.results_root, cfg["name"], seed).exists():
                pending_jobs.append((cfg, seed))

    n_skip = len(settings.configs) * len(settings.train_seeds) - len(pending_jobs)
    if n_skip:
        print(f"Resuming: {n_skip} run(s) already on disk, {len(pending_jobs)} remaining")

    if not pending_jobs:
        print("All runs already complete — nothing to do.")
        return

    tracker = ExperimentTracker(pending_jobs, label="Full experiment")
    exp_t0 = time.perf_counter()

    for cfg in settings.configs:
        tqdm.write("\n" + "=" * 60)
        tqdm.write(f"Config setup: {cfg['name']}")

        neighbors, N, edges = build_graph(cfg, settings.data_dir)
        deg_arr = np.array([len(neighbors[i]) for i in range(N)])
        tqdm.write(
            f"  N={N}  E={len(edges)}  avg_deg={deg_arr.mean():.2f}  "
            f"min/max={deg_arr.min()}/{deg_arr.max()}"
        )

        L0 = sample_loads(N, dist=cfg["load_dist"], mean=cfg["load_mean"], seed=cfg["load_seed"])
        B = cfg["budget_ratio"] * L0.sum()
        tqdm.write(f"  Load: {cfg['load_dist']} mean={L0.mean():.1f}  B={B:.0f}")

        indptr, indices = neighbors_to_csr(neighbors)
        tqdm.write("  Warming up Numba cascade kernel ...")
        _ = _simulate_cascade_csr(indptr, indices, L0, np.zeros_like(L0), np.zeros(N, dtype=np.bool_))

        baselines = baseline_allocations(neighbors, L0, B)
        anchor_name = cfg.get("anchor", "lrfsa")
        tqdm.write(f"  Estimating training p-grid from {anchor_name} baseline ...")
        p_grid_train = auto_p_grid_train(neighbors, L0, baselines[anchor_name], K=20, seed=0)
        tqdm.write(f"  Training p-grid: [{p_grid_train[0]:.3f}, {p_grid_train[-1]:.3f}]")

        for seed in settings.train_seeds:
            rpath = results_path(settings.results_root, cfg["name"], seed)
            apath = allocation_path(settings.results_root, cfg["name"], seed)

            if rpath.exists():
                tracker.skip(f"{cfg['name']} seed {seed:02d} already done")
                continue

            tracker.start_run(cfg["name"], seed)
            result_dict, best_S = run_one(
                cfg, seed, neighbors, L0, B, baselines, p_grid_train, settings
            )

            rpath.parent.mkdir(parents=True, exist_ok=True)
            with open(rpath, "w") as fh:
                json.dump(result_dict, fh, indent=2)
            np.save(apath, best_S)

            gnn_auc = result_dict["learned_gnn"]["auc"]
            lrfsa_auc = result_dict["lrfsa"]["auc"]
            tracker.finish_run(summary=f"GNN AUC={gnn_auc:.4f}  LR-FSA AUC={lrfsa_auc:.4f}")

    tracker.close()
    print(f"Total wall time: {format_duration(time.perf_counter() - exp_t0)}")
