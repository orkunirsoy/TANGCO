"""Runtime swap so training uses one fixed failure-fraction grid.

``tangco.engine/`` is not edited. Call ``apply_patches`` before training.
The replacement ignores the anchor survival curve and returns 41 evenly
spaced points on ``[0, 0.5]`` for every anchor and every network.
"""

from __future__ import annotations

import importlib

import numpy as np

FIXED_P_GRID = np.linspace(0.0, 0.5, 41)

_APPLIED = False


def fixed_p_grid_train(*args, **kwargs):
    del args, kwargs
    return FIXED_P_GRID.copy()


def _bind(module_name: str, attr: str, value) -> None:
    module = importlib.import_module(module_name)
    if hasattr(module, attr):
        setattr(module, attr, value)


def apply_patches() -> None:
    """Replace the anchor-band constructor on modules that already imported it."""
    global _APPLIED
    if _APPLIED:
        return

    import tangco.engine.evaluation as evaluation
    import tangco.engine.gnn_sweep as gnn_sweep

    evaluation.auto_p_grid_train = fixed_p_grid_train
    gnn_sweep.auto_p_grid_train = fixed_p_grid_train
    _bind("tangco.engine.experiment", "auto_p_grid_train", fixed_p_grid_train)
    _APPLIED = True
