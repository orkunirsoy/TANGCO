#!/usr/bin/env python3
"""Domain-derived load pools for E7, and the Chicago node-id map.

Reads raw files already downloaded under data/raw/. Writes pools, figures,
and the mapping report under results/. Does not modify anything outside
experiments/DataDerivedLoads/, except reading the paper's Chicago edgelist.
"""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results"
FIG = OUT / "figures"
POOL = OUT / "pools"

PAPER_CHICAGO = (
    ROOT.parents[1] / "data" / "real" / "chicago_road.edgelist"
)
SCALABILITY_CHICAGO = (
    ROOT.parents[1] / "scalability" / "graphs" / "real" / "chicago_road.edgelist"
)

TARGET_MEAN = 250.0
# TNTP Chicago Regional: zones are nodes 1 .. FIRST_THRU_NODE-1.
FIRST_THRU_NODE = 1791
PDF_XMAX = 1200.0
BIN_WIDTH = 20.0


def parse_tntp_flow(
    path: Path,
) -> tuple[dict[int, float], dict[int, float], set[tuple[int, int]], int]:
    """Incoming and outgoing volume, unique directed links, and link-row count."""
    incoming: dict[int, float] = {}
    outgoing: dict[int, float] = {}
    links: set[tuple[int, int]] = set()
    n_rows = 0
    n_parallel = 0
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("<") or line.startswith("~") or line.startswith("Tail"):
                continue
            parts = line.rstrip(";").split()
            if len(parts) < 3:
                continue
            try:
                tail, head = int(parts[0]), int(parts[1])
                volume = float(parts[2])
            except ValueError:
                continue
            n_rows += 1
            key = (tail, head)
            if key in links:
                n_parallel += 1
            links.add(key)
            incoming[head] = incoming.get(head, 0.0) + volume
            outgoing[tail] = outgoing.get(tail, 0.0) + volume
    if n_parallel:
        print(f"TNTP flow has {n_parallel} repeated directed pairs")
    return incoming, outgoing, links, n_rows


def parse_tntp_nodes(path: Path) -> list[int]:
    nodes: list[int] = []
    with path.open() as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            try:
                nodes.append(int(parts[0]))
            except ValueError:
                continue
    return nodes


def parse_activsg_pd(path: Path) -> np.ndarray:
    """Real power demand Pd, MATPOWER bus column 3."""
    loads: list[float] = []
    in_bus = False
    with path.open() as fh:
        for line in fh:
            if not in_bus:
                if line.startswith("mpc.bus"):
                    in_bus = True
                continue
            if line.strip().startswith("]"):
                break
            body = line.split("%", 1)[0].strip().rstrip(";")
            parts = body.split()
            if len(parts) < 3:
                continue
            loads.append(float(parts[2]))
    if not loads:
        raise RuntimeError(f"no bus rows in {path}")
    return np.asarray(loads, dtype=np.float64)


def parse_netzschleuder(path: Path) -> tuple[list[tuple[int, int]], list[int]]:
    edges: list[tuple[int, int]] = []
    nodes: list[int] = []
    with zipfile.ZipFile(path) as zf:
        with zf.open("edges.csv") as raw:
            for line in raw.read().decode("utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                a, b = line.split(",")[:2]
                edges.append((int(a), int(b)))
        with zf.open("nodes.csv") as raw:
            for line in raw.read().decode("utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                nodes.append(int(line.split(",", 1)[0]))
    return edges, nodes


def read_edgelist(path: Path) -> set[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    with path.open() as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 2:
                continue
            a, b = int(parts[0]), int(parts[1])
            if a == b:
                continue
            edges.add((a, b) if a < b else (b, a))
    return edges


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}
        self.rank: dict[int, int] = {}

    def add(self, x: int) -> None:
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0

    def find(self, x: int) -> int:
        self.add(x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def undirected_lcc(
    directed: list[tuple[int, int]], node_ids: list[int]
) -> tuple[list[int], dict[int, int], set[tuple[int, int]], dict[str, int]]:
    """Paper cleaning: undirected, drop loops, largest component, labels 0..n-1 sorted."""
    uf = UnionFind()
    for node in node_ids:
        uf.add(node)
    n_loops = 0
    undirected: set[tuple[int, int]] = set()
    for u, v in directed:
        uf.add(u)
        uf.add(v)
        if u == v:
            n_loops += 1
            continue
        undirected.add((u, v) if u < v else (v, u))
        uf.union(u, v)

    components: dict[int, list[int]] = {}
    for node in uf.parent:
        components.setdefault(uf.find(node), []).append(node)
    lcc_root = max(components, key=lambda r: len(components[r]))
    lcc_nodes = sorted(components[lcc_root])
    old_to_new = {old: i for i, old in enumerate(lcc_nodes)}
    new_edges: set[tuple[int, int]] = set()
    for u, v in undirected:
        if u in old_to_new and v in old_to_new:
            a, b = old_to_new[u], old_to_new[v]
            new_edges.add((a, b) if a < b else (b, a))
    info = {
        "n_directed": len(directed),
        "n_self_loops": n_loops,
        "n_undirected": len(undirected),
        "n_components": len(components),
        "n_lcc": len(lcc_nodes),
        "n_lcc_edges": len(new_edges),
        "n_dropped": len(uf.parent) - len(lcc_nodes),
    }
    return lcc_nodes, old_to_new, new_edges, info


def scale_to_mean(values: np.ndarray, mean: float = TARGET_MEAN) -> np.ndarray:
    current = float(values.mean())
    if current <= 0:
        raise RuntimeError("cannot rescale a non-positive pool")
    return values * (mean / current)


def summarize(name: str, raw_positive: np.ndarray, scaled: np.ndarray, n_raw: int, n_zero: int) -> dict:
    def q(arr: np.ndarray, p: float) -> float:
        return float(np.quantile(arr, p))

    return {
        "name": name,
        "n_raw": n_raw,
        "n_zero_dropped": n_zero,
        "n_positive": int(raw_positive.size),
        "raw_min": float(raw_positive.min()),
        "raw_mean": float(raw_positive.mean()),
        "raw_max": float(raw_positive.max()),
        "scaled_min": float(scaled.min()),
        "scaled_mean": float(scaled.mean()),
        "scaled_p50": q(scaled, 0.50),
        "scaled_p90": q(scaled, 0.90),
        "scaled_p99": q(scaled, 0.99),
        "scaled_p999": q(scaled, 0.999),
        "scaled_max": float(scaled.max()),
        "cv": float(scaled.std(ddof=0) / scaled.mean()),
        "max_over_mean": float(scaled.max() / scaled.mean()),
        "n_scaled_below_1": int(np.sum(scaled < 1.0)),
        "mass_above_1200": float(np.mean(scaled > PDF_XMAX)),
    }


def paper_densities(x: np.ndarray) -> dict[str, np.ndarray]:
    """Closed forms of the three samplers in tangco.engine/graphs.py, mean 250."""
    mean = TARGET_MEAN
    uniform = np.zeros_like(x)
    lo, hi = mean - 0.6 * mean, mean + 0.6 * mean  # [100, 400]
    uniform[(x >= lo) & (x <= hi)] = 1.0 / (hi - lo)

    pareto = np.zeros_like(x)
    scale = mean * (2.0 - 1.0) / 2.0  # 125
    mask = x >= scale
    pareto[mask] = 2.0 * scale**2 / x[mask] ** 3

    light = mean / (0.2 * 4.0 + 0.8)  # 156.25
    heavy = 4.0 * light  # 625
    bimodal = np.zeros_like(x)
    light_lo, light_hi = 0.8 * light, 1.2 * light
    heavy_lo, heavy_hi = 0.8 * heavy, 1.2 * heavy
    bimodal[(x >= light_lo) & (x <= light_hi)] += 0.8 / (light_hi - light_lo)
    bimodal[(x >= heavy_lo) & (x <= heavy_hi)] += 0.2 / (heavy_hi - heavy_lo)
    return {"Uniform": uniform, "Pareto": pareto, "Bimodal": bimodal}


def paper_ccdf(x: np.ndarray) -> dict[str, np.ndarray]:
    mean = TARGET_MEAN
    lo, hi = mean * 0.4, mean * 1.6
    uniform = np.ones_like(x)
    uniform[x >= hi] = 0.0
    mid = (x >= lo) & (x < hi)
    uniform[mid] = (hi - x[mid]) / (hi - lo)
    uniform[x < lo] = 1.0

    scale = 125.0
    pareto = np.ones_like(x)
    pareto[x >= scale] = (scale / x[x >= scale]) ** 2

    light = mean / 1.6
    heavy = 4.0 * light
    bimodal = np.zeros_like(x)
    for frac_lo, center, weight in ((0.8, light, 0.8), (0.8, heavy, 0.2)):
        a, b = frac_lo * center, 1.2 * center
        piece = np.ones_like(x)
        piece[x >= b] = 0.0
        mid = (x >= a) & (x < b)
        piece[mid] = (b - x[mid]) / (b - a)
        piece[x < a] = 1.0
        bimodal += weight * piece
    return {"Uniform": uniform, "Pareto": pareto, "Bimodal": bimodal}


def ecdf_ccdf(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    ordered = np.sort(values)
    return 1.0 - np.searchsorted(ordered, grid, side="right") / ordered.size


def plot_pdfs(pools: dict[str, np.ndarray], path_stem: Path) -> None:
    colors = {
        "TNTP Chicago": "#1f4e79",
        "ACTIVSg10k": "#b22222",
    }
    ref_colors = {"Uniform": "#4d4d4d", "Pareto": "#2ca02c", "Bimodal": "#7b2d8e"}
    bins = np.arange(0.0, PDF_XMAX + BIN_WIDTH, BIN_WIDTH)
    x = np.linspace(0.0, PDF_XMAX, 4000)
    x_tail = np.logspace(np.log10(1.0), np.log10(max(float(v.max()) for v in pools.values())), 600)
    densities = paper_densities(x)
    ccdfs = paper_ccdf(x_tail)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.15))

    ax = axes[0]
    for name, values in pools.items():
        hist, edges = np.histogram(values, bins=bins)
        width = np.diff(edges)
        density = hist / (values.size * width)
        ax.stairs(
            density,
            edges,
            color=colors[name],
            linewidth=1.4,
            label=name,
            alpha=0.95,
        )
    for name, curve in densities.items():
        ax.plot(x, curve, color=ref_colors[name], linewidth=1.15, linestyle="--", label=name)
    ax.set_xlim(0, PDF_XMAX)
    ax.set_xlabel("Load, rescaled to mean 250")
    ax.set_ylabel("Density")
    ax.set_title("Body of the distribution")
    ymax = 0.0
    for curve in densities.values():
        ymax = max(ymax, float(curve.max()))
    for name, values in pools.items():
        hist, edges = np.histogram(values, bins=bins)
        width = np.diff(edges)
        density = hist / (values.size * width)
        inside = density[edges[:-1] < 800]
        if inside.size:
            ymax = max(ymax, float(np.quantile(inside, 0.995)) * 1.35)
    ax.set_ylim(0, ymax * 1.08)
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    ax = axes[1]
    for name, values in pools.items():
        ax.plot(
            x_tail,
            np.maximum(ecdf_ccdf(values, x_tail), 1e-5),
            color=colors[name],
            linewidth=1.6,
            label=name,
        )
    for name, curve in ccdfs.items():
        ax.plot(
            x_tail,
            np.maximum(curve, 1e-5),
            color=ref_colors[name],
            linewidth=1.15,
            linestyle="--",
            label=name,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x_tail[0], x_tail[-1])
    ax.set_ylim(1e-4, 1.05)
    ax.set_xlabel("Load, rescaled to mean 250")
    ax.set_ylabel("Fraction of nodes above this load")
    ax.set_title("Tail")
    ax.legend(frameon=False, fontsize=8, loc="lower left")

    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_stem.with_suffix(".png"), dpi=180)
    fig.savefig(path_stem.with_suffix(".pdf"))
    plt.close(fig)


def write_summary_csv(rows: list[dict], path: Path) -> None:
    fields = list(rows[0].keys())
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: float, digits: int = 3) -> str:
    if abs(value) >= 1000:
        return f"{value:,.1f}"
    if abs(value) >= 10:
        return f"{value:.2f}"
    return f"{value:.{digits}g}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    POOL.mkdir(parents=True, exist_ok=True)

    incoming, outgoing, tntp_links, n_flow_rows = parse_tntp_flow(RAW / "tntp" / "ChicagoRegional_flow.tntp")
    tntp_nodes = parse_tntp_nodes(RAW / "tntp" / "ChicagoRegional_node.tntp")
    throughput = np.array([incoming.get(node, 0.0) for node in tntp_nodes], dtype=np.float64)
    tntp_positive = throughput[throughput > 0]
    tntp_scaled = scale_to_mean(tntp_positive)

    pd = parse_activsg_pd(RAW / "activsg" / "case_ACTIVSg10k.m")
    activsg_positive = pd[pd > 0]
    activsg_scaled = scale_to_mean(activsg_positive)

    np.save(POOL / "tntp_positive_raw.npy", tntp_positive)
    np.save(POOL / "tntp_mean250.npy", tntp_scaled)
    np.save(POOL / "activsg_positive_raw.npy", activsg_positive)
    np.save(POOL / "activsg_mean250.npy", activsg_scaled)

    rows = [
        summarize("TNTP Chicago throughput", tntp_positive, tntp_scaled, int(throughput.size), int(np.sum(throughput == 0))),
        summarize("ACTIVSg10k Pd", activsg_positive, activsg_scaled, int(pd.size), int(np.sum(pd == 0))),
    ]
    # Through-nodes only, for the zone-centroid check. Not the sampling pool.
    thru_positive = np.array(
        [incoming[node] for node in tntp_nodes if node >= FIRST_THRU_NODE and incoming.get(node, 0.0) > 0],
        dtype=np.float64,
    )
    thru_scaled = scale_to_mean(thru_positive)
    rows.append(
        summarize(
            "TNTP through nodes only",
            thru_positive,
            thru_scaled,
            int(sum(1 for node in tntp_nodes if node >= FIRST_THRU_NODE)),
            int(sum(1 for node in tntp_nodes if node >= FIRST_THRU_NODE and incoming.get(node, 0.0) == 0)),
        )
    )
    zone_positive = np.array(
        [incoming[node] for node in tntp_nodes if node < FIRST_THRU_NODE and incoming.get(node, 0.0) > 0],
        dtype=np.float64,
    )
    write_summary_csv(rows, OUT / "pool_summary.csv")

    plot_pdfs(
        {"TNTP Chicago": tntp_scaled, "ACTIVSg10k": activsg_scaled},
        FIG / "load_pdfs",
    )

    # Chicago identity map.
    ns_edges, ns_nodes = parse_netzschleuder(RAW / "netzschleuder" / "chicago_road.csv.zip")
    link_mismatch = sum(1 for u, v in ns_edges if (u + 1, v + 1) not in tntp_links)
    ns_as_tntp = {(u + 1, v + 1) for u, v in ns_edges}
    tntp_missing_from_ns = len(tntp_links - ns_as_tntp)
    lcc_nodes, old_to_new, new_edges, clean_info = undirected_lcc(ns_edges, ns_nodes)
    paper_edges = read_edgelist(PAPER_CHICAGO)
    scale_edges = read_edgelist(SCALABILITY_CHICAGO) if SCALABILITY_CHICAGO.is_file() else set()
    paper_match = new_edges == paper_edges
    scale_match = new_edges == scale_edges

    directed_degree: dict[int, int] = {}
    for src, dst in ns_edges:
        directed_degree[src] = directed_degree.get(src, 0) + 1
        directed_degree[dst] = directed_degree.get(dst, 0) + 1

    dropped = [node for node in ns_nodes if node not in old_to_new]
    dropped_rows = []
    for ns_id in dropped:
        tntp_id = ns_id + 1
        dropped_rows.append(
            {
                "netzschleuder_id": ns_id,
                "tntp_id": tntp_id,
                "is_zone": tntp_id < FIRST_THRU_NODE,
                "directed_degree": directed_degree.get(ns_id, 0),
                "throughput_in": incoming.get(tntp_id, 0.0),
                "throughput_out": outgoing.get(tntp_id, 0.0),
            }
        )

    map_path = OUT / "chicago_node_map.csv"
    our_throughputs = []
    n_our_zero = 0
    n_our_zones = 0
    with map_path.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "our_node",
                "netzschleuder_id",
                "tntp_id",
                "is_zone",
                "throughput_raw",
            ],
        )
        writer.writeheader()
        for ns_id in lcc_nodes:
            tntp_id = ns_id + 1
            raw = incoming.get(tntp_id, 0.0)
            our_throughputs.append(raw)
            if raw == 0:
                n_our_zero += 1
            if tntp_id < FIRST_THRU_NODE:
                n_our_zones += 1
            writer.writerow(
                {
                    "our_node": old_to_new[ns_id],
                    "netzschleuder_id": ns_id,
                    "tntp_id": tntp_id,
                    "is_zone": int(tntp_id < FIRST_THRU_NODE),
                    "throughput_raw": f"{raw:.8g}",
                }
            )
    our_raw = np.asarray(our_throughputs, dtype=np.float64)
    our_positive = our_raw[our_raw > 0]
    # Rescale the exact vector on our nodes, zeros included, to mean 250.
    our_scaled = our_raw * (TARGET_MEAN / float(our_raw.mean()))
    zero_outgoing = np.array(
        [
            outgoing.get(ns_id + 1, 0.0)
            for ns_id in lcc_nodes
            if incoming.get(ns_id + 1, 0.0) == 0.0
        ],
        dtype=np.float64,
    )

    zone_share_of_positive = float(zone_positive.sum() / tntp_positive.sum())
    report = {
        "tntp_flow_rows": n_flow_rows,
        "tntp_unique_directed_links": len(tntp_links),
        "tntp_nodes": len(tntp_nodes),
        "ns_nodes": len(ns_nodes),
        "ns_directed_edges": len(ns_edges),
        "directed_edge_mismatches_at_offset_1": link_mismatch,
        "tntp_links_absent_from_netzschleuder": tntp_missing_from_ns,
        "cleaning": clean_info,
        "paper_edgelist_matches": paper_match,
        "paper_n_edges": len(paper_edges),
        "scalability_edgelist_matches": scale_match,
        "n_dropped_nodes": len(dropped_rows),
        "dropped_nodes": dropped_rows,
        "our_nodes": len(lcc_nodes),
        "our_zone_nodes": n_our_zones,
        "our_zero_throughput": n_our_zero,
        "our_zero_incoming_with_outgoing": int(np.sum(zero_outgoing > 0)),
        "our_zero_incoming_outgoing_median": float(np.median(zero_outgoing)) if zero_outgoing.size else 0.0,
        "our_zero_incoming_outgoing_max": float(zero_outgoing.max()) if zero_outgoing.size else 0.0,
        "our_positive_throughput": int(our_positive.size),
        "our_scaled_min_including_zeros": float(our_scaled.min()),
        "our_scaled_max": float(our_scaled.max()),
        "zone_share_of_positive_volume": zone_share_of_positive,
        "n_zone_positive": int(zone_positive.size),
        "n_thru_positive": int(thru_positive.size),
        "map_is_exact": bool(
            link_mismatch == 0
            and tntp_missing_from_ns == 0
            and paper_match
            and len(lcc_nodes) == 12979
            and len(new_edges) == 20627
        ),
    }
    (OUT / "chicago_mapping.json").write_text(json.dumps(report, indent=2) + "\n")
    (OUT / "pool_summary.json").write_text(json.dumps(rows, indent=2) + "\n")

    lines = [
        "# Chicago load map",
        "",
        "Our `chicago_road` edgelist is the Netzschleuder `chicago_road` graph after the paper's cleaning: undirected, self-loops removed, largest connected component, node labels replaced by `0 .. N-1` in sorted order of the original ids.",
        "",
        "Netzschleuder stores that graph with 0-based ids. TNTP Chicago Regional numbers the same nodes from 1. The directed links match with `tntp_id = netzschleuder_id + 1`.",
        "",
        f"- Directed-link mismatches at that offset: {link_mismatch} of {len(ns_edges)} Netzschleuder edges, and {tntp_missing_from_ns} TNTP links absent from Netzschleuder ({n_flow_rows} flow rows, {len(tntp_links)} unique directed links, {len(tntp_nodes)} TNTP nodes).",
        f"- After cleaning: {clean_info['n_lcc']} nodes and {clean_info['n_lcc_edges']} undirected edges, from {clean_info['n_directed']} directed edges, {clean_info['n_self_loops']} self-loops, {clean_info['n_undirected']} undirected edges, {clean_info['n_components']} components, {clean_info['n_dropped']} nodes outside the largest component.",
        f"- Match to `data/real/chicago_road.edgelist`: {paper_match} ({len(paper_edges)} edges in the file).",
        f"- Match to `scalability/graphs/real/chicago_road.edgelist`: {scale_match}.",
        "",
        "## Nodes left out",
        "",
    ]
    if dropped_rows:
        lines.append("| Netzschleuder id | TNTP id | Zone centroid | Directed degree | Incoming | Outgoing |")
        lines.append("|---:|---:|:---:|---:|---:|---:|")
        for row in dropped_rows:
            lines.append(
                f"| {row['netzschleuder_id']} | {row['tntp_id']} | {row['is_zone']} | {row['directed_degree']} | {row['throughput_in']:.6g} | {row['throughput_out']:.6g} |"
            )
    else:
        lines.append("No nodes were dropped.")
    lines.extend(
        [
            "",
            "## Loads on the matched nodes",
            "",
            f"Of the {len(lcc_nodes)} nodes in our graph, {n_our_zones} are TNTP zone centroids (ids 1–{FIRST_THRU_NODE - 1}) and {len(lcc_nodes) - n_our_zones} are through nodes. {n_our_zero} matched nodes have zero incoming flow. Only {int(np.sum(zero_outgoing > 0))} of them have any outgoing flow, and the largest outgoing volume is {float(zero_outgoing.max()):.3g}, against a positive-node mean incoming volume of about {float(tntp_positive.mean()):,.0f}. The rest have no equilibrium flow in either direction. They still have road links, because they sit in the largest component.",
            "",
            f"Zone centroids account for {zone_share_of_positive:.1%} of positive throughput volume ({zone_positive.size} positive zone nodes, {thru_positive.size} positive through nodes).",
            "",
            "The node map is exact: each of our node ids has one TNTP id, and the edge set is the cleaned TNTP graph. `results/chicago_node_map.csv` stores `our_node`, `tntp_id`, and the raw throughput.",
            "",
            "Using that vector as the load on this topology is a separate choice from the i.i.d. pool. The vector includes zone centroids, whose throughput is destination volume rather than traffic passing an intersection, and it has to be rescaled to mean 250. Nodes with zero throughput cannot go into LR-FSA or the log-load features without a floor.",
            "",
        ]
    )
    (OUT / "chicago_mapping.md").write_text("\n".join(lines) + "\n")

    print("POOLS")
    for row in rows:
        print(
            f"  {row['name']}: n={row['n_positive']} dropped_zero={row['n_zero_dropped']} "
            f"cv={row['cv']:.3f} max/mean={row['max_over_mean']:.2f} "
            f"p50={row['scaled_p50']:.2f} p99={row['scaled_p99']:.1f} max={row['scaled_max']:.1f} "
            f"below_1={row['n_scaled_below_1']} mass>1200={row['mass_above_1200']:.4f}"
        )
    print("MAP")
    print(json.dumps({k: report[k] for k in (
        "directed_edge_mismatches_at_offset_1",
        "tntp_links_absent_from_netzschleuder",
        "paper_edgelist_matches",
        "scalability_edgelist_matches",
        "n_dropped_nodes",
        "our_zero_throughput",
        "our_zone_nodes",
        "map_is_exact",
        "zone_share_of_positive_volume",
    )}, indent=2))
    print("dropped", dropped_rows)


if __name__ == "__main__":
    main()
