"""Rebuild a stored main-paper job (K=3, uniform load, B=0.75) from results/gnn_uniform_B075."""

import json

import numpy as np

from _env import HERE, PROJECT_ROOT

import tangco.engine.gnn_sweep as gnn_sweep
from tangco.engine.baselines import baseline_allocations
from tangco.engine.graphs import sample_loads

STORED_ROOT = PROJECT_ROOT / "results" / "gnn_uniform_B075"
NETWORK_MANIFEST = HERE / "configs" / "unif_degree_B075.json"


def stored_jobs():
    """One job per (network, anchor, seed) in the ablation network set."""
    manifest = json.loads(NETWORK_MANIFEST.read_text())
    return manifest, gnn_sweep.expand_gnn_jobs(manifest, PROJECT_ROOT)


def stored_dir(job):
    return STORED_ROOT.joinpath(*job.output_parts())


def load_network(job, manifest):
    """Graph, the stored uniform loads, budget, and heuristic allocations for a job."""
    neighbors, n, _ = gnn_sweep.load_graph_for_job(job, PROJECT_ROOT, PROJECT_ROOT / "data")
    meta = json.loads((stored_dir(job) / "run_meta.json").read_text())
    l0 = sample_loads(n, dist=meta["condition"]["load_dist"], mean=meta["condition"]["load_mean"],
                      seed=int(meta["load_seed"]))
    budget = float(meta["condition"]["budget_ratio"]) * float(l0.sum())
    return neighbors, l0, budget, baseline_allocations(neighbors, l0, budget), meta


def load_stored(job):
    d = stored_dir(job)
    return np.load(d / "best_S.npy"), json.loads((d / "result.json").read_text())
