import numpy as np

# Keep the owner object alive so Python cannot reuse its id for a different
# graph while the cached CSR remains live.
_CSR_CACHE_OWNER: list | None = None
_CSR_CACHE_VALUE: tuple[np.ndarray, np.ndarray] | None = None


def neighbors_to_csr(neighbors: list) -> tuple[np.ndarray, np.ndarray]:
    """Convert list-of-lists adjacency to CSR, cached for the current graph."""
    global _CSR_CACHE_OWNER, _CSR_CACHE_VALUE
    if _CSR_CACHE_OWNER is neighbors and _CSR_CACHE_VALUE is not None:
        return _CSR_CACHE_VALUE

    N = len(neighbors)
    deg = np.fromiter((len(neighbors[i]) for i in range(N)), dtype=np.int32, count=N)
    indptr = np.empty(N + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(deg, out=indptr[1:])
    indices = np.empty(int(indptr[-1]), dtype=np.int32)
    pos = 0
    for i in range(N):
        nbrs = neighbors[i]
        ln = len(nbrs)
        if ln > 0:
            indices[pos: pos + ln] = np.asarray(nbrs, dtype=np.int32)
            pos += ln

    _CSR_CACHE_OWNER = neighbors
    _CSR_CACHE_VALUE = (indptr, indices)
    return indptr, indices
