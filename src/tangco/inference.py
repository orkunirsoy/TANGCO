"""Graph-level allocation with the released Global models."""
from pathlib import Path

import numpy as np
import torch

from .engine.allocation import allocation_from_logits, make_base_logits
from .engine.baselines import baseline_allocations
from .engine.graphs import build_neighbors, compute_node_features
from .engine.evaluation import estimate_auc
from .evaluation import ANCHORS
from experiments.rq2_transferability.context import compute_context, node_degrees
from experiments.rq2_transferability.policy import MessagePassingPolicy, build_graph_wiring

WEIGHTS = Path(__file__).resolve().parents[2] / "checkpoints/global"


def allocate(edges, loads, budget, *, seed=0, anchor="select", device="cpu"):
    """Return spare capacities in node order and the chosen anchor.

    Use zero-based undirected edges. A fixed anchor skips simulator selection.
    """
    loads = np.asarray(loads, dtype=np.float64)
    if loads.ndim != 1 or len(loads) < 2 or not np.all(np.isfinite(loads) & (loads > 0)):
        raise ValueError("Provide one finite positive load per node")
    if not np.isfinite(budget) or budget <= 0 or not np.isfinite(loads.sum()):
        raise ValueError("Invalid budget or total load")
    if seed not in (0, 1, 2) or anchor not in (*ANCHORS, "select"):
        raise ValueError("Unknown training seed or anchor")
    edges = list(edges)
    for u, v in edges:
        if u == v or any(not isinstance(i, (int, np.integer)) or not 0 <= i < len(loads)
                         for i in (u, v)):
            raise ValueError("Expected zero-based edges without self loops")
    graph = build_neighbors(len(loads), edges)
    if any(not nbrs for nbrs in graph):
        raise ValueError("Every node must have a neighbor")
    bases = baseline_allocations(graph, loads, budget)
    features = torch.from_numpy(compute_node_features(graph, loads)).to(device)
    context = torch.from_numpy(compute_context(loads, node_degrees(graph), budget)).to(device)
    src, dst, inv = (v.to(device) for v in build_graph_wiring(graph))
    candidates = {}
    for name in ANCHORS if anchor == "select" else (anchor,):
        path = WEIGHTS / f"{name}_seed{seed}" / "checkpoint.pt"
        ck = torch.load(path, map_location=device, weights_only=True)
        cfg = ck["model_config"]
        policy = MessagePassingPolicy(in_dim=cfg["in_dim"], hidden=cfg["hidden"],
                                      layers=cfg["mp_layers"], context_dim=cfg["context_dim"],
                                      context_hidden=cfg["context_hidden"]).to(device)
        policy.load_state_dict(ck["best_policy_state"])
        policy.eval()
        with torch.no_grad():
            delta = policy(features, src=src, dst=dst, inv_deg=inv, context=context)
            logits = make_base_logits(bases[name], budget, 1., torch.device(device))
            v, _, _ = allocation_from_logits(delta, logits, budget, tau=1., sigma=0., device=device)
        if not np.isfinite(v).all() or min(v) < 0 or not np.isclose(v.sum(), budget, rtol=1e-5):
            raise ArithmeticError("Invalid policy output")
        candidates[name] = v
    if anchor == "select":
        grid = np.linspace(0., .5, 101)
        def score(name):
            return estimate_auc(graph, loads, candidates[name], grid, K=100, seed=20261004)[0]
        anchor = max(ANCHORS, key=score)
    return candidates[anchor], anchor
