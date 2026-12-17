"""Betweenness-initialized loads, cached per graph.

This is Motter–Lai's *initial* load (unnormalized betweenness with endpoints),
rescaled to the paper mean. Loads are then held and redistributed locally;
shortest paths are not recomputed as the graph fragments.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

CACHE_DIR = Path(__file__).resolve().parent / "cache" / "betweenness"


def rescale_to_mean(raw: np.ndarray, mean: float) -> np.ndarray:
    x = np.asarray(raw, dtype=np.float64)
    x = np.clip(x, 0.0, None)
    if not np.isfinite(x).all() or x.sum() <= 0.0:
        x = np.ones_like(x)
    x = x * (mean / x.mean())
    x = np.clip(x, 1.0, None)
    x = x * (mean / x.mean())
    return x.astype(np.float64)


def compute_betweenness(neighbors: list) -> np.ndarray:
    import networkx as nx

    n = len(neighbors)
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    for u, nbrs in enumerate(neighbors):
        for v in nbrs:
            if u < v:
                graph.add_edge(u, v)
    scores = nx.betweenness_centrality(graph, normalized=False, endpoints=True)
    return np.array([float(scores[i]) for i in range(n)], dtype=np.float64)


def cache_path(graph_id: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in graph_id)
    return CACHE_DIR / f"{safe}.npy"


def betweenness_loads(neighbors: list, mean: float = 250.0, graph_id: str | None = None) -> np.ndarray:
    raw = None
    path = cache_path(graph_id) if graph_id else None
    if path is not None and path.is_file():
        raw = np.load(path)
        if raw.shape[0] != len(neighbors):
            raw = None
    if raw is None:
        raw = compute_betweenness(neighbors)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, raw)
            tmp.replace(path)
    return rescale_to_mean(raw, mean)
