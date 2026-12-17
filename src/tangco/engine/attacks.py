import numpy as np


def sample_attack_mask(N: int, p: float, rng) -> np.ndarray:
    """Sample a random attack mask that removes floor(p*N) nodes."""
    k = int(np.floor(p * N))
    attacked = np.zeros(N, dtype=np.bool_)
    if k > 0:
        idx = rng.choice(N, size=k, replace=False)
        attacked[idx] = True
    return attacked


def precompute_attacks(N: int, p_grid, K: int, seed: int = 123) -> dict:
    """Pre-generate K independent attack masks for each p in p_grid."""
    rng = np.random.default_rng(seed)
    return {
        float(p): np.stack([sample_attack_mask(N, float(p), rng) for _ in range(K)])
        for p in p_grid
    }


def precompute_nested_attacks(N: int, p_grid, K: int, seed: int = 123) -> dict:
    """Pre-generate K nested attack sequences: the attacked set grows with p.

    For each replicate, nodes are ordered once; at attack fraction p we remove
    the first floor(p*N) nodes in that order. Thus p=0.10 is a subset of p=0.11.
    """
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(N) for _ in range(K)]
    out: dict[float, np.ndarray] = {}
    for p in p_grid:
        k = int(np.floor(float(p) * N))
        masks = []
        for perm in perms:
            attacked = np.zeros(N, dtype=np.bool_)
            if k > 0:
                attacked[perm[:k]] = True
            masks.append(attacked)
        out[float(p)] = np.stack(masks)
    return out
