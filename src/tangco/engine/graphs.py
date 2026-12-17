from __future__ import annotations

from pathlib import Path

import numpy as np


def read_edgelist(path: str | Path) -> tuple[list[tuple[int, int]], int]:
    """
    Read an undirected edge list (one ``u v`` pair per line, zero-based).

    Returns ``(edges, num_nodes)`` where ``num_nodes = max_index + 1``.
    """
    path = Path(path)
    edges: list[tuple[int, int]] = []
    max_node = -1
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            u, v = int(parts[0]), int(parts[1])
            max_node = max(max_node, u, v)
            if u != v:
                edges.append((u, v))
    if max_node < 0:
        raise ValueError(f"No edges found in {path}")
    return edges, max_node + 1


def load_edgelist_graph(path: str | Path) -> tuple[list, int, list[tuple[int, int]]]:
    """Load an edgelist file and return ``(neighbors, N, edges)``."""
    edges, n_from_file = read_edgelist(path)
    if not edges:
        raise ValueError(f"Edge list is empty: {path}")
    n_from_edges = max(max(u, v) for u, v in edges) + 1
    n = max(n_from_file, n_from_edges)
    neighbors = build_neighbors(n, edges)
    return neighbors, n, edges


def build_neighbors(num_nodes: int, edges_undirected: list) -> list:
    """Build adjacency list from undirected edge list (no self-loops, deduped)."""
    neigh = [[] for _ in range(num_nodes)]
    for u, v in edges_undirected:
        if u == v:
            continue
        neigh[u].append(v)
        neigh[v].append(u)
    return [list(set(lst)) for lst in neigh]


def er_graph(N: int, avg_degree: float, seed: int = 42) -> list:
    """Erdos-Renyi random graph with approximately avg_degree mean degree."""
    if N <= 1:
        return []
    rng = np.random.default_rng(seed)
    p = avg_degree / (N - 1)
    i, j = np.triu_indices(N, 1)
    keep = rng.random(len(i)) < p
    return list(zip(i[keep].tolist(), j[keep].tolist()))


def scale_free_graph(N: int, m: int, seed: int = 42) -> list:
    """Barabasi-Albert scale-free graph with m attachments per new node."""
    if N <= 1:
        return []
    rng = np.random.default_rng(seed)
    m = max(1, min(m, N - 1))
    deg = np.zeros(N, dtype=np.float64)

    edges = [(a, b) for a in range(m + 1) for b in range(a + 1, m + 1)]
    for a in range(m + 1):
        deg[a] = m

    for i in range(m + 1, N):
        total = deg[:i].sum()
        if total <= 0:
            break
        probs = deg[:i] / total
        targets = rng.choice(i, size=m, replace=False, p=probs)
        for j in targets:
            edges.append((min(j, i), max(j, i)))
            deg[j] += 1
        deg[i] = m

    return edges

def sample_loads(N, dist, mean=250.0, seed=43):
    rng = np.random.default_rng(seed)

    if dist == "uniform":
        # symmetric around mean, range [mean/2.5, mean*1.5] approximately
        half = mean * 0.6
        L0 = rng.uniform(mean - half, mean + half, size=N)

    elif dist == "pareto":
        # shape a=2 gives heavy tail with finite variance
        # pareto(a) has mean a/(a-1), so scale to hit target mean
        a = 2.0
        L0 = (rng.pareto(a=a, size=N) + 1) * (mean * (a - 1) / a)

    elif dist == "gaussian":
        # std = 20% of mean, clip at zero to avoid negatives
        L0 = rng.normal(loc=mean, scale=mean * 0.2, size=N)
        L0 = np.clip(L0, 1.0, None)

    elif dist == "bimodal":
        # 20% heavy nodes, 80% light nodes, means chosen so overall mean is right
        # heavy mean = 4 * light mean, solve: 0.2*heavy + 0.8*light = mean
        light_mean = mean / (0.2 * 4 + 0.8)
        heavy_mean = 4 * light_mean
        mask = rng.random(size=N) < 0.2
        L0 = np.where(
            mask,
            rng.uniform(heavy_mean * 0.8, heavy_mean * 1.2, size=N),
            rng.uniform(light_mean * 0.8, light_mean * 1.2, size=N),
        )

    else:
        raise ValueError(f"Unknown load distribution: {dist!r}")

    # final safety clip — no zeros or negatives regardless of distribution
    L0 = np.clip(L0, 1.0, None)
    return L0.astype(np.float64)


def compute_node_features(neighbors, L0, extended=True):
    """
    Compute per-node features for the GNN.

    Basic (extended=False):   [log(L0), log(deg+1)]
    Extended (extended=True): above + [log(mean_nbr_L0), log(max_nbr_L0),
                                        log(var_nbr_L0+1), log(2hop_deg+1)]
    """
    N = len(neighbors)
    deg = np.array([len(neighbors[i]) for i in range(N)], dtype=np.float64)
    eps = 1e-8

    basic = np.stack([np.log(L0 + eps), np.log(deg + 1.0)], axis=1)

    if not extended:
        return basic.astype(np.float32)

    mean_nbr_L0 = np.zeros(N)
    max_nbr_L0  = np.zeros(N)
    var_nbr_L0  = np.zeros(N)
    two_hop_deg = np.zeros(N)

    for i, nbrs in enumerate(neighbors):
        if not nbrs:
            continue
        nbr_loads = L0[nbrs]
        mean_nbr_L0[i] = nbr_loads.mean()
        max_nbr_L0[i]  = nbr_loads.max()
        var_nbr_L0[i]  = nbr_loads.var()
        two_hop_deg[i]  = sum(len(neighbors[j]) for j in nbrs)

    extended_feats = np.stack([
        np.log(mean_nbr_L0 + eps),
        np.log(max_nbr_L0  + eps),
        np.log(var_nbr_L0  + 1.0),
        np.log(two_hop_deg + 1.0),
    ], axis=1)

    return np.concatenate([basic, extended_feats], axis=1).astype(np.float32)
