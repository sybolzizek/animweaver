"""Finite stroke fields on a row-ordered parametric surface grid."""

import numpy as np


def stroke_field(x, y, polyline, radius):
    """Return signed nearest segment distance and normalized arclength.

    Values outside radius have infinite distance and zero weight coordinate.
    Grid rows must have constant, ascending y. Vertical tangents are supported.
    """
    x, y = np.broadcast_arrays(x, y)
    p = np.asarray(polyline, float)
    if (
        x.ndim != 2
        or not x.size
        or p.ndim != 2
        or p.shape[1] != 2
        or len(p) < 2
        or not np.isfinite(p).all()
        or not 0 < radius < np.inf
        or not np.all(y == y[:, :1])
        or np.any(np.diff(y[:, 0]) < 0)
    ):
        raise ValueError("Expected a row-ordered grid, finite path and positive radius")
    delta = np.diff(p, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    arc = np.r_[0.0, np.cumsum(lengths)]
    if not arc[-1]:
        raise ValueError("Zero length path")
    distance = np.full(x.shape, np.inf)
    t = np.zeros(x.shape)
    for i, ((a, b), (dx, dy), length) in enumerate(zip(p, delta, lengths)):
        if not length:
            continue
        lo = y[:, 0].searchsorted(min(b, b + dy) - radius)
        hi = y[:, 0].searchsorted(max(b, b + dy) + radius, side="right")
        rows, cols = np.nonzero(abs(x[lo:hi] - a) <= radius + abs(dx))
        idx = (rows + lo, cols)
        u, v = x[idx] - a, y[idx] - b
        f = np.clip((u * dx + v * dy) / length**2, 0.0, 1.0)
        d = np.hypot(u - f * dx, v - f * dy)
        take = (d <= radius) & (d < abs(distance[idx]))
        at = (idx[0][take], idx[1][take])
        distance[at] = np.copysign(d[take], (dx * v - dy * u)[take])
        t[at] = (arc[i] + length * f[take]) / arc[-1]
    return distance, t


def swept_profile(x, y, path, lobes, *, step=2.0, power=1.0):
    """Integrate a smooth cross-section along a finite path in grid units.

    Each lobe is (signed offset, Gaussian radius, height). Tangent smoothing
    keeps the two banks continuous around endpoints and at nearest-point ties.
    Unlike a signed-distance lookup, there is no extrapolated end-plane.
    """
    x, y = np.broadcast_arrays(x, y)
    p, shapes = np.asarray(path, float), np.asarray(lobes, float)
    if (
        p.ndim != 2
        or p.shape[1] != 2
        or shapes.ndim != 2
        or shapes.shape[1] != 3
        or not len(shapes)
        or not np.isfinite(shapes).all()
        or np.any(shapes[:, 1] <= 0)
        or x.ndim != 2
        or not x.size
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or np.any(y != y[:, :1])
        or np.any(np.diff(y[:, 0]) < 0)
        or not np.isfinite(p).all()
        or not np.isfinite([power, step]).all()
        or power < 0
        or step <= 0
    ):
        raise ValueError("Invalid grid, path or profile")
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if not arc[-1]:
        raise ValueError("Zero length path")
    n = max(3, int(np.ceil(arc[-1] / min(step, shapes[:, 1].min()))))
    t = (np.arange(n) + 0.5) / n
    points = np.stack([np.interp(t * arc[-1], arc, v) for v in p.T], axis=1)
    tangent = np.gradient(points, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    out = np.zeros(x.shape)
    for shift, radius, height in shapes:
        sigma = max(arc[-1] / n * 1.5, 0.58 * radius)
        reach = 4 * max(radius, sigma)
        gain = height * (arc[-1] / n) / (np.sqrt(np.pi) * sigma)
        for (a, b), (dx, dy), t0 in zip(points, tangent, t):
            a, b = a - shift * dy, b + shift * dx
            lo, hi = np.searchsorted(y[:, 0], [b - reach, b + reach])
            i, j = np.nonzero(abs(x[lo:hi] - a) < reach)
            i += lo
            u, v = x[i, j] - a, y[i, j] - b
            k = ((dx * u + dy * v) / sigma) ** 2 + ((dx * v - dy * u) / radius) ** 2
            out[i, j] += gain * np.sin(np.pi * t0) ** power * np.exp(-k)
    return out


def registered_span(rgb, bounds, *, channel=0, tolerance=0.12):
    """Refine row extents against border colour using a coarse outline prior.

    Bounds are inclusive x coordinates. Rows without confident contrast use
    the prior. Scale is relative to row width, independent of RGB range.
    """
    rgb = np.asarray(rgb, float)
    bounds = np.asarray(bounds, float)
    if (
        rgb.ndim != 3
        or rgb.shape[2] != 3
        or bounds.shape != (len(rgb), 2)
        or not np.isfinite(rgb).all()
        or not np.isfinite(bounds).all()
        or not 0 < tolerance < 0.5
        or np.any(bounds[:, 1] <= bounds[:, 0])
        or np.any(bounds < 0)
        or np.any(bounds >= rgb.shape[1])
    ):
        raise ValueError("Invalid RGB raster or row bounds")
    signal = rgb[:, :, channel] - np.min(rgb, axis=2)
    base = np.median(signal[:, [0, -1]], axis=1, keepdims=True)
    peak = np.percentile(signal - base, 95)
    if peak <= 0:
        return bounds.copy()
    hit = signal > base + peak * 0.035
    x = np.arange(signal.shape[1])
    valid = hit & np.roll(hit, 1, axis=1) & np.roll(hit, -1, axis=1)
    out = bounds.copy()
    window = tolerance * (bounds[:, 1] - bounds[:, 0])
    for side in range(2):
        selected = valid & (abs(x - bounds[:, side, None]) <= window[:, None])
        loc = (
            selected.argmax(1)
            if side == 0
            else len(x) - 1 - selected[:, ::-1].argmax(1)
        )
        out[:, side] = np.where(selected.any(1), loc, bounds[:, side])
    return out
