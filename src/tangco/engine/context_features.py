"""Reusable graph- and task-level context features.

The canonical context contains nine static graph features followed by the
budget ratio and a load-dispersion feature.  Inputs are undirected adjacency
lists whose node labels are the integer positions ``0, ..., N - 1``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
import math
import random
from typing import Any

import numpy as np


SCHEMA_VERSION = 1
DEGREE_PERCENTILES = (1, 10, 50, 90, 99)
DEFAULT_MAX_LANDMARKS = 64

STATIC_FEATURE_NAMES = (
    "log_num_nodes",
    "log_mean_degree",
    "log_degree_p01_normalized",
    "log_degree_p10_normalized",
    "log_degree_p50_normalized",
    "log_degree_p90_normalized",
    "log_degree_p99_normalized",
    "log_approx_average_shortest_path",
    "global_transitivity",
)
TASK_FEATURE_NAMES = ("budget_ratio", "log1p_load_cv")
CONTEXT_FEATURE_NAMES = STATIC_FEATURE_NAMES + TASK_FEATURE_NAMES
NUM_STATIC_FEATURES = len(STATIC_FEATURE_NAMES)
NUM_CONTEXT_FEATURES = len(CONTEXT_FEATURE_NAMES)


def _validated_adjacency(
    neighbors: Sequence[Iterable[int]],
) -> tuple[tuple[int, ...], ...]:
    """Return a canonical adjacency tuple after validating an undirected graph."""
    if isinstance(neighbors, (str, bytes)) or not isinstance(neighbors, Sequence):
        raise TypeError("neighbors must be a sequence of neighbor iterables")
    num_nodes = len(neighbors)
    if num_nodes == 0:
        raise ValueError("neighbors must contain at least one node")

    adjacency: list[tuple[int, ...]] = []
    adjacency_sets: list[set[int]] = []
    for node, row in enumerate(neighbors):
        if isinstance(row, (str, bytes)):
            raise TypeError(f"neighbors[{node}] must be an iterable of node indices")
        try:
            raw_row = list(row)
        except TypeError as exc:
            raise TypeError(
                f"neighbors[{node}] must be an iterable of node indices"
            ) from exc

        validated: list[int] = []
        for neighbor in raw_row:
            if isinstance(neighbor, (bool, np.bool_)) or not isinstance(
                neighbor, (int, np.integer)
            ):
                raise TypeError(
                    f"neighbor index {neighbor!r} at node {node} is not an integer"
                )
            neighbor = int(neighbor)
            if neighbor < 0 or neighbor >= num_nodes:
                raise ValueError(
                    f"neighbor index {neighbor} at node {node} is outside "
                    f"[0, {num_nodes})"
                )
            if neighbor == node:
                raise ValueError(f"self-loop found at node {node}")
            validated.append(neighbor)

        row_set = set(validated)
        if len(row_set) != len(validated):
            raise ValueError(f"duplicate neighbor found at node {node}")
        adjacency_sets.append(row_set)
        adjacency.append(tuple(sorted(row_set)))

    for node, row in enumerate(adjacency):
        for neighbor in row:
            if node not in adjacency_sets[neighbor]:
                raise ValueError(
                    "adjacency must be symmetric for an undirected graph: "
                    f"{node} lists {neighbor}, but {neighbor} does not list {node}"
                )
    return tuple(adjacency)


def _approx_average_reachable_distance(
    adjacency: tuple[tuple[int, ...], ...],
    *,
    max_landmarks: int,
    seed: int,
) -> float:
    """Estimate mean distance over reachable ordered pairs from BFS landmarks."""
    if isinstance(max_landmarks, bool) or not isinstance(
        max_landmarks, (int, np.integer)
    ):
        raise TypeError("max_landmarks must be an integer")
    if int(max_landmarks) <= 0:
        raise ValueError("max_landmarks must be positive")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer")

    num_nodes = len(adjacency)
    sample_size = min(int(max_landmarks), num_nodes)
    if sample_size == num_nodes:
        landmarks = range(num_nodes)
    else:
        landmarks = random.Random(int(seed)).sample(range(num_nodes), sample_size)

    total_distance = 0
    reachable_pairs = 0
    distances = np.empty(num_nodes, dtype=np.int64)
    for source in landmarks:
        distances.fill(-1)
        distances[source] = 0
        queue: deque[int] = deque([source])
        while queue:
            node = queue.popleft()
            next_distance = int(distances[node]) + 1
            for neighbor in adjacency[node]:
                if distances[neighbor] < 0:
                    distances[neighbor] = next_distance
                    queue.append(neighbor)

        reachable = distances > 0
        total_distance += int(distances[reachable].sum())
        reachable_pairs += int(reachable.sum())

    if reachable_pairs == 0:
        raise ValueError(
            "average reachable distance is undefined for a graph with no edges"
        )
    return total_distance / reachable_pairs


def _global_transitivity(
    adjacency: tuple[tuple[int, ...], ...],
) -> float:
    """Compute closed wedges divided by all wedges."""
    adjacency_sets = tuple(set(row) for row in adjacency)
    wedges = sum(len(row) * (len(row) - 1) // 2 for row in adjacency)
    if wedges == 0:
        return 0.0

    closed_wedges = 0
    for row in adjacency:
        for left_position, left in enumerate(row):
            left_neighbors = adjacency_sets[left]
            for right in row[left_position + 1 :]:
                closed_wedges += right in left_neighbors
    return float(closed_wedges / wedges)


def compute_static_graph_features(
    neighbors: Sequence[Iterable[int]],
    *,
    seed: int,
    max_landmarks: int = DEFAULT_MAX_LANDMARKS,
) -> np.ndarray:
    """Compute the canonical nine static graph features.

    The approximate path length is deterministic for a fixed adjacency list,
    ``seed``, and ``max_landmarks``.  Distances to unreachable nodes are
    excluded, so disconnected inputs remain well-defined when they contain at
    least one edge.
    """
    adjacency = _validated_adjacency(neighbors)
    num_nodes = len(adjacency)
    degrees = np.fromiter(
        (len(row) for row in adjacency), dtype=np.float64, count=num_nodes
    )
    mean_degree = float(degrees.mean())
    if mean_degree <= 0.0:
        raise ValueError("log mean degree is undefined for a graph with no edges")

    degree_quantiles = np.percentile(degrees, DEGREE_PERCENTILES)
    normalized_quantiles = np.log(
        (degree_quantiles + 1.0) / (mean_degree + 1.0)
    )
    average_distance = _approx_average_reachable_distance(
        adjacency, max_landmarks=max_landmarks, seed=seed
    )

    features = np.concatenate(
        (
            np.asarray(
                [
                    math.log(num_nodes),
                    math.log(mean_degree),
                ],
                dtype=np.float64,
            ),
            normalized_quantiles.astype(np.float64, copy=False),
            np.asarray(
                [
                    math.log(average_distance),
                    _global_transitivity(adjacency),
                ],
                dtype=np.float64,
            ),
        )
    )
    if features.shape != (NUM_STATIC_FEATURES,) or not np.all(np.isfinite(features)):
        raise RuntimeError("static feature computation produced invalid values")
    return features


def assemble_raw_context(
    static_features: Sequence[float] | np.ndarray,
    *,
    budget_ratio: float,
    loads: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Append task features to static features in canonical schema order."""
    static = np.asarray(static_features, dtype=np.float64)
    if static.shape != (NUM_STATIC_FEATURES,):
        raise ValueError(
            f"static_features must have shape ({NUM_STATIC_FEATURES},), "
            f"got {static.shape}"
        )
    if not np.all(np.isfinite(static)):
        raise ValueError("static_features must contain only finite values")

    try:
        budget = float(budget_ratio)
    except (TypeError, ValueError) as exc:
        raise TypeError("budget_ratio must be a real scalar") from exc
    if not math.isfinite(budget) or budget < 0.0:
        raise ValueError("budget_ratio must be finite and nonnegative")

    load_array = np.asarray(loads, dtype=np.float64)
    if load_array.ndim != 1 or load_array.size == 0:
        raise ValueError("loads must be a nonempty one-dimensional sequence")
    if not np.all(np.isfinite(load_array)):
        raise ValueError("loads must contain only finite values")
    if np.any(load_array < 0.0):
        raise ValueError("loads must be nonnegative")
    mean_load = float(load_array.mean())
    if mean_load <= 0.0:
        raise ValueError("mean load must be positive to compute load CV")
    load_cv = float(load_array.std(ddof=0) / mean_load)

    return np.concatenate(
        (static, np.asarray([budget, math.log1p(load_cv)], dtype=np.float64))
    )


def fit_context_normalizer(
    contexts: Sequence[Sequence[float]] | np.ndarray,
) -> dict[str, Any]:
    """Fit a population mean/std normalizer and return JSON-safe metadata."""
    array = np.asarray(contexts, dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2 or array.shape[1] != NUM_CONTEXT_FEATURES:
        raise ValueError(
            f"contexts must have shape (n, {NUM_CONTEXT_FEATURES}), "
            f"got {array.shape}"
        )
    if array.shape[0] == 0:
        raise ValueError("contexts must contain at least one sample")
    if not np.all(np.isfinite(array)):
        raise ValueError("contexts must contain only finite values")

    mean = array.mean(axis=0)
    observed_std = array.std(axis=0, ddof=0)
    zero_variance = observed_std == 0.0
    safe_std = observed_std.copy()
    safe_std[zero_variance] = 1.0
    return {
        "schema_version": SCHEMA_VERSION,
        "feature_names": list(CONTEXT_FEATURE_NAMES),
        "num_samples": int(array.shape[0]),
        "mean": mean.tolist(),
        "std": safe_std.tolist(),
        "zero_variance": zero_variance.tolist(),
    }


def normalize_contexts(
    contexts: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    normalizer: Mapping[str, Any],
) -> np.ndarray:
    """Normalize one context vector or a batch using fitted metadata."""
    array = np.asarray(contexts, dtype=np.float64)
    if array.ndim not in (1, 2) or array.shape[-1] != NUM_CONTEXT_FEATURES:
        raise ValueError(
            f"contexts must end with dimension {NUM_CONTEXT_FEATURES}, "
            f"got {array.shape}"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("contexts must contain only finite values")
    if not isinstance(normalizer, Mapping):
        raise TypeError("normalizer must be mapping metadata from fit_context_normalizer")

    if normalizer.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"normalizer schema_version must be {SCHEMA_VERSION}"
        )
    if list(normalizer.get("feature_names", ())) != list(CONTEXT_FEATURE_NAMES):
        raise ValueError("normalizer feature_names do not match the context schema")
    try:
        mean = np.asarray(normalizer["mean"], dtype=np.float64)
        std = np.asarray(normalizer["std"], dtype=np.float64)
    except KeyError as exc:
        raise ValueError(f"normalizer is missing {exc.args[0]!r}") from exc
    if mean.shape != (NUM_CONTEXT_FEATURES,) or std.shape != (
        NUM_CONTEXT_FEATURES,
    ):
        raise ValueError("normalizer mean and std must match the context schema")
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
        raise ValueError("normalizer mean and std must be finite")
    if np.any(std <= 0.0):
        raise ValueError("normalizer std values must be positive")
    return (array - mean) / std


def context_schema_metadata() -> dict[str, Any]:
    """Return JSON-serializable metadata describing the canonical schema."""
    return {
        "schema_version": SCHEMA_VERSION,
        "num_features": NUM_CONTEXT_FEATURES,
        "feature_names": list(CONTEXT_FEATURE_NAMES),
        "static_feature_names": list(STATIC_FEATURE_NAMES),
        "task_feature_names": list(TASK_FEATURE_NAMES),
        "degree_percentiles": list(DEGREE_PERCENTILES),
        "default_max_landmarks": DEFAULT_MAX_LANDMARKS,
        "distance_sampling": "uniform_without_replacement_bfs_landmarks",
        "transforms": {
            "log_num_nodes": "ln(N)",
            "log_mean_degree": "ln(mean_degree)",
            "degree_percentiles": "ln((percentile + 1) / (mean_degree + 1))",
            "log_approx_average_shortest_path": (
                "ln(mean reachable distance from sampled landmarks)"
            ),
            "global_transitivity": "closed_wedges / wedges",
            "budget_ratio": "identity",
            "log1p_load_cv": "ln(1 + population_std(loads) / mean(loads))",
        },
    }


# Singular spelling is convenient when normalizing one context vector.
normalize_context = normalize_contexts


__all__ = [
    "CONTEXT_FEATURE_NAMES",
    "DEFAULT_MAX_LANDMARKS",
    "DEGREE_PERCENTILES",
    "NUM_CONTEXT_FEATURES",
    "NUM_STATIC_FEATURES",
    "SCHEMA_VERSION",
    "STATIC_FEATURE_NAMES",
    "TASK_FEATURE_NAMES",
    "assemble_raw_context",
    "compute_static_graph_features",
    "context_schema_metadata",
    "fit_context_normalizer",
    "normalize_context",
    "normalize_contexts",
]
