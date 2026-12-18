"""Domain-derived load pools for the E7 sweeps.

The saved pools are the positive source values, rescaled to mean 250, clipped
at 1, and rescaled to mean 250 again. A graph draw is an i.i.d. sample from
that pool, passed through the same clip-and-rescale so the vector the
simulator sees has mean 250 and no load below 1.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POOL_DIR = HERE / "data" / "pools"
SOURCE_DIR = HERE / "results" / "pools"
TARGET_MEAN = 250.0
LOAD_FLOOR = 1.0

POOL_NAMES = {
    "tntp": "tntp_floor1_mean250.npy",
    "activsg": "activsg_floor1_mean250.npy",
}


def clip_and_rescale(values: np.ndarray, mean: float = TARGET_MEAN, floor: float = LOAD_FLOOR) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all() or float(values.mean()) <= 0.0:
        raise ValueError("load pool must be finite and have a positive mean")
    scaled = values * (mean / float(values.mean()))
    scaled = np.maximum(scaled, floor)
    scaled = scaled * (mean / float(scaled.mean()))
    # The second rescale can put a floored value a hair under the floor.
    scaled = np.maximum(scaled, floor)
    return scaled


def build_sampling_pools() -> None:
    """Write the floored pools from the positive mean-250 arrays."""
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    for name, filename in POOL_NAMES.items():
        source = SOURCE_DIR / f"{name}_mean250.npy"
        if not source.is_file():
            raise FileNotFoundError(f"missing {source}; run analyze_loads.py first")
        pooled = clip_and_rescale(np.load(source))
        np.save(POOL_DIR / filename, pooled)


def load_pool(dist: str) -> np.ndarray:
    if dist not in POOL_NAMES:
        raise ValueError(f"unknown domain-derived load distribution {dist!r}")
    path = POOL_DIR / POOL_NAMES[dist]
    if not path.is_file():
        build_sampling_pools()
    pool = np.load(path)
    if pool.ndim != 1 or pool.size == 0:
        raise ValueError(f"pool {path} is empty")
    return pool


def draw_empirical(dist: str, n: int, mean: float, seed: int) -> np.ndarray:
    pool = load_pool(dist)
    draw = np.random.default_rng(int(seed)).choice(pool, size=int(n), replace=True)
    return clip_and_rescale(draw, mean=float(mean))
