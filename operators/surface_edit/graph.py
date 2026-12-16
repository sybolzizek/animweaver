import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra


def _graph(vertices, triangles):
    p = np.asarray(vertices, float)
    f = np.asarray(triangles)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("Expected finite XYZ points")
    if (
        f.ndim != 2
        or f.shape[1] != 3
        or not len(f)
        or not np.issubdtype(f.dtype, np.integer)
        or f.min() < 0
        or f.max() >= len(p)
    ):
        raise ValueError("Expected in-range triangle indices")
    a, b, c = p[f].transpose(1, 0, 2)
    if np.any(np.linalg.norm(np.cross(b - a, c - a), axis=1) == 0):
        raise ValueError("Degenerate triangle")
    edges = np.unique(
        np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0
    )
    i, j = edges.T
    lengths = np.linalg.norm(p[i] - p[j], axis=1)
    graph = coo_matrix((lengths, (i, j)), shape=(len(p), len(p))).tocsr()
    return p, f, edges, graph


def _distance(graph, seeds, radius):
    if not radius > 0:
        raise ValueError("Expected positive radius")
    return dijkstra(graph, directed=False, indices=seeds, min_only=True, limit=radius)


def _block(ids, jac, n):
    # [observation, supporting vertex, residual coordinate, XYZ]
    m, k, d, _ = jac.shape
    row = np.broadcast_to(np.arange(m * d).reshape(m, 1, d, 1), jac.shape)
    # The XYZ stride can overflow a perfectly valid uint16 mesh index.
    col = np.broadcast_to(
        ids.astype(np.intp, copy=False)[:, :, None, None] * 3 + np.arange(3), jac.shape
    )
    return csr_matrix(
        (jac.ravel(), (row.ravel(), col.ravel())), shape=(m * d, 3 * n)
    )
