"""One-sided tissue wrap and transfer in a local rest frame. No asset conventions."""

import numpy as np


def wrap_patch(skin, support, mask, *, direction, radius, blur, padding=0.0):
    """Return displacements and a sparse transfer from inner surface samples.

    The rolling paraboloid selects the outermost support for each projected
    sample. Area resampling before diffusion avoids bias towards dense meshes.
    A row sum is the effective mask, including the fade at unsupported edges.
    Use transfer @ values for weights, displacement modes or source labels.
    All distances, including padding, are in mesh units, along direction.
    """
    from scipy.spatial import cKDTree
    from scipy.sparse import csr_matrix

    p, v, n = [np.asarray(x, float) for x in (skin, support, direction)]
    if (
        any(x.ndim != 2 or x.shape[1] != 3 or not len(x) for x in (p, v))
        or n.shape != (3,)
        or np.linalg.norm(n) < 1e-10
        or not all(np.isfinite(x).all() for x in (p, v, n, radius, blur))
        or min(radius, blur) <= 0
    ):
        raise ValueError("Invalid patch, projection or distance")
    m, h = [np.broadcast_to(np.asarray(x, float), (len(p),)) for x in (mask, padding)]
    if not np.isfinite([m, h]).all() or np.any((m < 0) | (m > 1)) or (h < 0).any():
        raise ValueError("Invalid patch mask or padding")
    n = n / np.linalg.norm(n)
    s = np.cross(n, np.eye(3)[np.argmin(abs(n))])
    s /= np.linalg.norm(s)
    axes = np.stack((s, np.cross(n, s)), 1)
    shape = (len(p), len(v))
    ids = np.flatnonzero(m > 0)
    if not len(ids):
        return np.zeros_like(p), csr_matrix(shape)
    # Local origin keeps the sampling lattice translation invariant.
    origin = p[ids].mean(0)
    uv = (p[ids] - origin) @ axes
    inner = (v - origin) @ axes
    step = min(radius, blur) * 0.5
    lo = uv.min(0) - 3 * blur
    hi = uv.max(0) + 3 * blur
    if np.prod(np.ceil((hi - lo) / step) + 1) > 2000000:
        raise ValueError("Split the patch or increase the sampling distance")
    size = np.ceil((hi - lo) / step - 1e-10).astype(int) + 1
    grid = lo + np.indices(size).reshape(2, -1).T * step
    top = np.empty(len(grid))
    index = np.full(len(grid), -1, dtype=int)
    depth = (v - origin) @ n
    tree = cKDTree(inner)
    for start in range(0, len(grid), 1024):
        section = grid[start : start + 1024]
        hits = cKDTree(section).sparse_distance_matrix(
            tree, 2 * radius * (1 + 1e-10), output_type="coo_matrix"
        )
        score = depth[hits.col] - hits.data**2 / (2 * radius)
        best = np.full(len(section), -np.inf)
        np.maximum.at(best, hits.row, score)
        win = score == best[hits.row]
        index[start + hits.row[win]] = hits.col[win]
        top[start : start + len(section)] = best
    near = cKDTree(uv).sparse_distance_matrix(
        cKDTree(grid), 3 * blur * (1 + 1e-10), output_type="coo_matrix"
    )
    i, j = near.row, near.col
    weight = np.exp(-0.5 * (near.data / blur) ** 2)
    full = np.bincount(i, weight, minlength=len(ids))
    keep = index[j] >= 0
    i, j, weight = i[keep], j[keep], weight[keep]
    total = np.bincount(i, weight, minlength=len(ids))
    coverage = np.clip(total / np.maximum(full, 1e-12), 0, 1)
    mix = m[ids] * coverage**2 * (3 - 2 * coverage)
    alpha = weight * (mix / np.maximum(total, 1e-12))[i]
    transfer = csr_matrix((alpha, (ids[i], index[j])), shape=shape)
    z = np.bincount(i, alpha * top[j], minlength=len(ids))
    delta = np.zeros_like(p)
    delta[ids] = (z + mix * (h[ids] - (p[ids] - origin) @ n))[:, None] * n
    return delta, transfer


def transport_weights(base, source, transfer, influence=1.0):
    """Transport unit-sum skin weights, retaining the existing bind off the patch."""
    from scipy.sparse import issparse

    a = np.asarray(base, float)
    b = source.tocsr() if issparse(source) else np.asarray(source, float)

    def invalid(x):
        values = x.data if issparse(x) else x
        return (
            not np.isfinite(values).all()
            or (values < 0).any()
            or not np.allclose(x.sum(1), 1, atol=1e-6)
        )

    if (
        a.ndim != 2
        or b.ndim != 2
        or a.shape[1] != b.shape[1]
        or transfer.shape != (len(a), b.shape[0])
        or invalid(a)
        or invalid(b)
        or not np.isfinite(transfer.data).all()
        or (transfer.data < 0).any()
    ):
        raise ValueError("Invalid binding or transfer")
    gain = np.broadcast_to(np.asarray(influence, float), (len(a),))[:, None]
    mix = np.asarray(transfer.sum(axis=1)).reshape(-1, 1)
    if (
        not np.isfinite(gain).all()
        or (gain < 0).any()
        or (gain > 1).any()
        or (mix > 1 + 1e-8).any()
    ):
        raise ValueError("Invalid transfer or influence")
    out = transfer @ b
    return a * (1 - gain * mix.clip(0, 1)) + gain * (
        out.toarray() if issparse(out) else out
    )
