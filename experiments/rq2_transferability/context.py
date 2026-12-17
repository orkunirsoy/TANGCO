"""Global context for FiLM-conditioned TANGCOpre.

Every training instance is one (graph, load vector, budget). The context for
that instance is computed from that instance alone, so there is no
dataset-wide normalization to fit or store.

The vector has 16 entries, in this order:

    budget_ratio                                  B / sum(loads)
    load_min   load_q25 ... load_max   load_cv    shape of the loads
    degree_min degree_q25 ... degree_max degree_cv shape of the degrees
    mean_degree                                   graph density

The load and degree blocks use the same summary: min, 25th, 50th, 75th and
90th percentile, and max, each divided by the mean, then the coefficient of
variation. Dividing by the mean makes those blocks describe shape only, which
is why mean degree is added separately to represent the graph density.
"""

import numpy as np


SUMMARY_STATS = ["min", "q25", "q50", "q75", "q90", "max", "cv"]

FEATURE_NAMES = (
    ["budget_ratio"]
    + [f"load_{stat}" for stat in SUMMARY_STATS]
    + [f"degree_{stat}" for stat in SUMMARY_STATS]
    + ["mean_degree"]
)
CONTEXT_DIM = len(FEATURE_NAMES)

# These can be large (a Pareto load maximum, a hub's degree, a dense graph)
# and would swamp the other entries, which all sit near 1. log(1 + x) keeps
# them on the same scale.
LOG_SCALED_FEATURES = ["load_max", "degree_max", "degree_cv", "mean_degree"]


def summarize_distribution(values):
    """Min, q25, q50, q75, q90, and max divided by the mean, then the CV."""
    values = np.asarray(values, dtype=np.float64)
    mean = values.mean() + 1e-8

    return [
        values.min() / mean,
        np.percentile(values, 25) / mean,
        np.percentile(values, 50) / mean,
        np.percentile(values, 75) / mean,
        np.percentile(values, 90) / mean,
        values.max() / mean,
        values.std() / mean,
    ]


def node_degrees(neighbors):
    """Degree of every node from an adjacency list."""
    return np.array([len(row) for row in neighbors], dtype=np.float64)


def compute_context(loads, degrees, budget_B):
    """Return the 16-entry context for one graph, load vector, and budget."""
    loads = np.asarray(loads, dtype=np.float64)
    degrees = np.asarray(degrees, dtype=np.float64)
    if len(loads) != len(degrees):
        raise ValueError("loads and degrees must have one entry per node")

    budget_ratio = budget_B / loads.sum()
    features = (
        [budget_ratio]
        + summarize_distribution(loads)
        + summarize_distribution(degrees)
        + [degrees.mean()]
    )

    context = dict(zip(FEATURE_NAMES, features))
    for name in LOG_SCALED_FEATURES:
        context[name] = np.log1p(context[name])

    vector = np.array([context[name] for name in FEATURE_NAMES], dtype=np.float32)
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"context has non-finite values: {context}")
    return vector
