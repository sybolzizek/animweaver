"""Estimate an unoriented surface-fiber field from a registered grayscale camera."""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def fiber_field(gray, *, scale=1.0, window=2.0):
    a = np.asarray(gray, float)
    if (
        a.ndim != 2
        or not np.isfinite(a).all()
        or min(a.shape) < 4
        or not 0 < scale <= window
        or not np.isfinite(window)
    ):
        raise ValueError("invalid strand field")
    high = gaussian_filter(a, scale) - gaussian_filter(a, window * 2.0)
    y, x = np.gradient(high)

    def blur(z):
        return gaussian_filter(z, window)

    xx, xy, yy = blur(x * x), blur(x * y), blur(y * y)
    angle = 0.5 * np.arctan2(-2 * xy, yy - xx)
    coherence = np.hypot(2 * xy, xx - yy) / np.maximum(xx + yy, 1.0e-12)
    strength = np.sqrt(xx + yy)
    return np.stack(
        [np.cos(2 * angle), np.sin(2 * angle), coherence, strength], axis=-1
    )


def trace_fibers(field, centers, directions, lengths, count, *, prior=0.28):
    """Integrate both ways from image-space seeds. Sign follows the root-to-tip hint."""
    f = np.asarray(field, float)
    p, d = map(lambda a: np.asarray(a, float), (centers, directions))
    lengths = np.broadcast_to(np.asarray(lengths, float), (len(p),))
    if (
        p.ndim != 2
        or p.shape[1] != 2
        or p.shape != d.shape
        or not len(p)
        or f.ndim != 3
        or f.shape[2] != 4
        or not np.isfinite(f).all()
        or not np.isfinite([p, d]).all()
        or not np.isfinite(lengths).all()
        or np.any(lengths <= 0)
        or not isinstance(count, int)
        or count < 2
        or prior <= 0
    ):
        raise ValueError("invalid paths")

    def unit(x):
        n = np.linalg.norm(x, axis=-1, keepdims=True)
        if np.any(n < 1.0e-10):
            raise ValueError("undefined strand direction")
        return x / n

    d = unit(d)
    step = lengths[:, None] / (count - 1)

    def field_at(x, prev):
        u, v, w, energy = [
            map_coordinates(m, x.T[::-1], order=1, mode="nearest")
            for m in f.transpose(2, 0, 1)
        ]
        a = 0.5 * np.arctan2(v, u)
        tang = np.c_[np.cos(a), np.sin(a)]
        hint = unit(prev + d)
        tang *= np.where((tang * hint).sum(1) < 0, -1.0, 1.0)[:, None]
        conf = w * (energy > 1.0e-8)
        return unit(tang * conf[:, None] + prior * hint)

    result = np.empty((len(p), count, 2))
    for sign in [-1, 1]:
        x = p.copy()
        prev = d
        start = (count - 1) // 2 if sign < 0 else (count + 1) // 2
        for k in range(start, -1 if sign < 0 else count, sign):
            t = sign * step * (abs(k - (count - 1) / 2) if k == start else 1.0)
            prev = field_at(x + 0.5 * t * field_at(x, prev), prev)
            x = x + t * prev
            result[:, k] = x
    return result
