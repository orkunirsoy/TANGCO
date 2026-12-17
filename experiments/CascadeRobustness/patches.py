"""Runtime swaps so ``tangco.engine`` uses the variant cascade and loads.

Nothing under ``tangco.engine/`` is edited. Import this module first, then
call ``apply_patches`` before any training or evaluation entry point.
"""

from __future__ import annotations

import importlib
from typing import Any

from cascade_variants import parse_redist_mode
from loads import betweenness_loads

_STATE: dict[str, Any] = {
    "redist_mode": 0,
    "neighbors": None,
    "graph_id": None,
    "applied": False,
}


def set_redist_mode(value) -> int:
    mode = parse_redist_mode(value)
    _STATE["redist_mode"] = mode
    return mode


def set_graph_context(neighbors, graph_id: str | None) -> None:
    _STATE["neighbors"] = neighbors
    _STATE["graph_id"] = graph_id


def current_redist_mode() -> int:
    return int(_STATE["redist_mode"])


def graph_id_for_job(job) -> str:
    if getattr(job, "is_real_world", False) or getattr(job, "realization_id", None) is None:
        return str(job.family)
    return f"{job.family}_r{int(job.realization_id):02d}"


def graph_id_for_path(path) -> str:
    from pathlib import Path

    return Path(path).stem


def _bind(module_name: str, attr: str, value) -> None:
    module = importlib.import_module(module_name)
    if hasattr(module, attr):
        setattr(module, attr, value)


def apply_patches(redist=None) -> int:
    """Replace cascade kernels and load sampling on already-imported modules."""
    if redist is not None:
        set_redist_mode(redist)
    mode = current_redist_mode()

    import tangco.engine.baseline_sweep as baseline_sweep
    import tangco.engine.cascade as orig_cascade
    import tangco.engine.evaluation as evaluation
    import tangco.engine.gnn_sweep as gnn_sweep
    import tangco.engine.graphs as graphs

    import cascade_variants as variants

    def simulate(indptr, indices, L0, S, attacked, max_rounds=10_000):
        return variants._simulate_cascade_csr(
            indptr, indices, L0, S, attacked, max_rounds, current_redist_mode()
        )

    def simulate_stats(indptr, indices, L0, S, attacked, max_rounds=10_000):
        return variants._simulate_cascade_csr_with_stats(
            indptr, indices, L0, S, attacked, max_rounds, current_redist_mode()
        )

    def mean_survival(indptr, indices, L0_arr, S_arr, attack_mat):
        return variants._mean_survival_parallel(
            indptr, indices, L0_arr, S_arr, attack_mat, current_redist_mode()
        )

    orig_sample_loads = graphs.sample_loads
    orig_load_edgelist = graphs.load_edgelist_graph
    orig_load_graph_for_job = gnn_sweep.load_graph_for_job

    def sample_loads(N, dist, mean=250.0, seed=43):
        if dist == "betweenness":
            neighbors = _STATE["neighbors"]
            if neighbors is None:
                raise RuntimeError("betweenness loads need a graph in context; load the graph first")
            if len(neighbors) != int(N):
                raise RuntimeError(
                    f"betweenness context has N={len(neighbors)} but sample_loads asked for {N}"
                )
            return betweenness_loads(neighbors, mean=float(mean), graph_id=_STATE["graph_id"])
        return orig_sample_loads(N, dist, mean=mean, seed=seed)

    def load_edgelist_graph(path):
        result = orig_load_edgelist(path)
        set_graph_context(result[0], graph_id_for_path(path))
        return result

    def load_graph_for_job(job, project_root, data_dir):
        result = orig_load_graph_for_job(job, project_root, data_dir)
        set_graph_context(result[0], graph_id_for_job(job))
        return result

    for module_name in (
        "tangco.engine.cascade",
        "tangco.engine.evaluation",
        "tangco.engine.gnn_sweep",
        "tangco.engine.baseline_sweep",
        "tangco.engine.experiment",
        "tangco.engine.transfer_sweep",
        "tangco.engine.multi_family_transfer_sweep",
    ):
        _bind(module_name, "_simulate_cascade_csr", simulate)
        _bind(module_name, "_simulate_cascade_csr_with_stats", simulate_stats)
        _bind(module_name, "_mean_survival_parallel", mean_survival)

    orig_cascade.simulate_cascade = variants.simulate_cascade
    evaluation._simulate_cascade_csr_with_stats = simulate_stats
    evaluation._mean_survival_parallel = mean_survival
    gnn_sweep._simulate_cascade_csr = simulate
    baseline_sweep._simulate_cascade_csr = simulate

    graphs.sample_loads = sample_loads
    graphs.load_edgelist_graph = load_edgelist_graph
    gnn_sweep.sample_loads = sample_loads
    gnn_sweep.load_edgelist_graph = load_edgelist_graph
    gnn_sweep.load_graph_for_job = load_graph_for_job
    baseline_sweep.sample_loads = sample_loads
    baseline_sweep.load_edgelist_graph = load_edgelist_graph

    _STATE["applied"] = True
    return mode
