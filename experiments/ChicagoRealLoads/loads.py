"""TNTP equilibrium throughput as the load on the actual Chicago topology.

`data/chicago_node_map.csv` maps every node of our `chicago_road.edgelist`
(0 .. 12978) to its TNTP Chicago Regional id and raw throughput (sum of
equilibrium flow on incoming links). The map was checked edge for edge
(`DataDerivedLoads/results/chicago_mapping.md`). Zero-throughput nodes and
zone centroids are kept; the vector is rescaled to mean 250 and clipped at 1,
the same clip-and-rescale the paper's samplers and E7 use.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAP_PATH = HERE / "data" / "chicago_node_map.csv"
N_CHICAGO = 12979


def clip_and_rescale(values: np.ndarray, mean: float = 250.0, floor: float = 1.0) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    scaled = values * (mean / float(values.mean()))
    scaled = np.maximum(scaled, floor)
    scaled = scaled * (mean / float(scaled.mean()))
    return np.maximum(scaled, floor)


def chicago_throughput(n: int, mean: float = 250.0) -> np.ndarray:
    raw = np.full(N_CHICAGO, np.nan)
    with MAP_PATH.open() as fh:
        for row in csv.DictReader(fh):
            raw[int(row["our_node"])] = float(row["throughput_raw"])
    if np.isnan(raw).any():
        raise ValueError("node map does not cover every Chicago node")
    if int(n) != N_CHICAGO:
        raise ValueError(f"expected the Chicago graph with {N_CHICAGO} nodes, got {n}")
    return clip_and_rescale(raw, mean=float(mean))
