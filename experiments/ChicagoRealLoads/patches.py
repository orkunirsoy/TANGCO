"""Swap the load sampler for the fixed Chicago throughput vector.

The seed is ignored for this distribution: the load is data, not a draw.
Nothing under ``tangco.engine/`` is edited.
"""

from __future__ import annotations

from loads import chicago_throughput

_APPLIED = False


def apply_patches() -> None:
    global _APPLIED
    if _APPLIED:
        return
    import tangco.engine.baseline_sweep as baseline_sweep
    import tangco.engine.gnn_sweep as gnn_sweep
    import tangco.engine.graphs as graphs

    original = graphs.sample_loads

    def sample_loads(N, dist, mean=250.0, seed=43):
        if dist == "tntp_chicago_exact":
            return chicago_throughput(int(N), float(mean))
        return original(N, dist, mean=mean, seed=seed)

    graphs.sample_loads = sample_loads
    gnn_sweep.sample_loads = sample_loads
    baseline_sweep.sample_loads = sample_loads
    _APPLIED = True
