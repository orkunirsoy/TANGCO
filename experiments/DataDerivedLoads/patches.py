"""Swap the load sampler. The cascade kernel stays the paper's equal split.

Nothing under ``tangco.engine/`` is edited. Call ``apply_patches`` before
``gnn_sweep.run_manifest``.
"""

from __future__ import annotations

from pools import draw_empirical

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
        if dist in {"tntp", "activsg"}:
            return draw_empirical(dist, int(N), float(mean), int(seed))
        return original(N, dist, mean=mean, seed=seed)

    graphs.sample_loads = sample_loads
    gnn_sweep.sample_loads = sample_loads
    baseline_sweep.sample_loads = sample_loads
    _APPLIED = True
