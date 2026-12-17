"""Runtime swap so training and evaluation use max-load attacks.

``tangco.engine/`` is not edited. Call ``apply_patches`` before any
training or evaluation entry point. The replacement ignores the requested
sample count and the caller's attack seed: there is one mask per failure
fraction, and it is a function of the loads only.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np

from attacks import TIE_SEED, precompute_maxload_attacks

_STATE: dict[str, Any] = {"L0": None, "applied": False}
_ORIG_ESTIMATE = None
_ORIG_SAMPLE_LOADS = None


def set_current_loads(L0) -> None:
    _STATE["L0"] = np.asarray(L0, dtype=np.float64).copy()


def current_loads():
    loads = _STATE["L0"]
    if loads is None:
        raise RuntimeError("max-load attacks need the current load vector; sample loads first")
    return loads


def patched_precompute_attacks(N: int, p_grid, K: int, seed: int = 123) -> dict:
    del K, seed
    loads = current_loads()
    if int(loads.shape[0]) != int(N):
        raise RuntimeError(f"stored loads have N={loads.shape[0]} but attacks were requested for {N}")
    return precompute_maxload_attacks(loads, p_grid, tie_seed=TIE_SEED)


def patched_estimate_auc(neighbors, L0, S, p_grid, attacks_by_p=None, K=5, seed=0):
    """Force the anchor-band curve onto the max-load masks.

    ``auto_p_grid_train`` calls ``estimate_auc`` without a mask dict, which
    would otherwise draw uniform random failures. The band has to be the
    region where the anchor collapses under this attack.
    """
    del K, seed
    if attacks_by_p is None:
        set_current_loads(L0)
        attacks_by_p = precompute_maxload_attacks(L0, p_grid, tie_seed=TIE_SEED)
    return _ORIG_ESTIMATE(neighbors, L0, S, p_grid, attacks_by_p=attacks_by_p)


def patched_sample_loads(N, dist, mean=250.0, seed=43):
    loads = _ORIG_SAMPLE_LOADS(N, dist, mean=mean, seed=seed)
    set_current_loads(loads)
    return loads


def _bind(module_name: str, attr: str, value) -> None:
    module = importlib.import_module(module_name)
    if hasattr(module, attr):
        setattr(module, attr, value)


def apply_patches() -> None:
    """Replace attack sampling and the band estimator on imported modules."""
    global _ORIG_ESTIMATE, _ORIG_SAMPLE_LOADS
    if _STATE["applied"]:
        return

    import tangco.engine.attacks as attacks
    import tangco.engine.eval_methods as eval_methods
    import tangco.engine.evaluation as evaluation
    import tangco.engine.gnn_sweep as gnn_sweep
    import tangco.engine.graphs as graphs
    import tangco.engine.training as training

    _ORIG_ESTIMATE = evaluation.estimate_auc
    _ORIG_SAMPLE_LOADS = graphs.sample_loads

    attacks.precompute_attacks = patched_precompute_attacks
    training.precompute_attacks = patched_precompute_attacks
    eval_methods.precompute_attacks = patched_precompute_attacks
    evaluation.estimate_auc = patched_estimate_auc
    eval_methods.estimate_auc = patched_estimate_auc

    graphs.sample_loads = patched_sample_loads
    gnn_sweep.sample_loads = patched_sample_loads
    _bind("tangco.engine.baseline_sweep", "sample_loads", patched_sample_loads)

    _STATE["applied"] = True
