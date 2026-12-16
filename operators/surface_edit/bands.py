"""Transfer level-wise half-width residuals along connected surface bands."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix
from .graph import _distance


def band_field(points, faces, levels, correction, seeds, mask, *, radius, passes=6):
    """XYZ in local frame, Y up. Return signed half-width corrections per vertex."""
    p = np.asarray(points, float)
    f = np.asarray(faces)
    s = np.asarray(seeds)
    y = np.asarray(levels, float)
    v = np.asarray(correction, float)
    m = np.asarray(mask, float)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or f.ndim != 2
        or f.shape[1] != 3
        or f.dtype.kind not in "iu"
        or not len(f)
        or f.min() < 0
        or f.max() >= len(p)
    ):
        raise ValueError("invalid mesh")
    if (
        y.ndim != 1
        or len(y) < 2
        or v.shape != y.shape
        or np.any(np.diff(y) <= 0)
        or m.shape != (len(p),)
        or np.any((m < 0) | (m > 1))
        or not all(np.isfinite(a).all() for a in (p, y, v, m))
        or not np.isfinite(radius)
        or radius <= 0
        or not isinstance(passes, int)
        or passes < 0
    ):
        raise ValueError("invalid bands")
    if (
        s.ndim != 1
        or s.dtype.kind not in "iu"
        or not len(s)
        or s.min() < 0
        or s.max() >= len(p)
        or np.any(m[s] <= 0)
    ):
        raise ValueError("invalid seeds")
    a, b = f[:, [0, 1, 2]].ravel(), f[:, [1, 2, 0]].ravel()
    keep = (m[a] > 0) & (m[b] > 0) & (p[a, 0] * p[b, 0] > 0)
    e = np.unique(np.sort(np.c_[a[keep], b[keep]], axis=1), axis=0)
    i, j = e.T
    dist = np.linalg.norm(p[i] - p[j], axis=1)
    g = coo_matrix((dist, (i, j)), shape=(len(p), len(p))).tocsr()
    t = np.clip(1 - _distance(g, s, radius) / radius, 0, 1)
    influence = t * t * (3 - 2 * t)
    g = g + g.T
    g.data[:] = 1
    degree = np.maximum(1, np.asarray(g.sum(1)).ravel())
    for _ in range(passes):
        influence = 0.5 * (influence + g @ influence / degree)
    width = PchipInterpolator(y, v)(np.clip(p[:, 1], y[0], y[-1]))
    return np.sign(p[:, 0]) * width * m * influence
