"""Guide-centred lock bundles for layered native hair.

A long hairstyle is built from a small set of editable lock centre lines, each
expanded into a tapered bundle of native strands.  This module keeps the lock
centre line, the width profile, root rebinding, coherent waves and per-strand
radii together so a production script does not have to re-implement the
same bundle ad hoc.

The routines are pure NumPy.  Blender objects/materials are created by the
caller; ``rebind`` is an optional callback so the same code works with a
``SurfaceSampler`` from Blender or with synthetic test geometry.
"""

import numpy as np

from .fiber import curl_layers


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    if (n < 1e-10).any():
        raise ValueError("singular guide")
    return v / n


def _scatter_lock(guide, width, count, *, seed=0, clusters=8, flyaway=0.08, tip_spread=0.0):
    """Scatter coherent sub-locks around a sampled guide in its moving frame.

    Adapted from the pure-NumPy implementation in ``surface_edit.strands`` so
    hair construction can run inside Blender's NumPy-only interpreter.
    """
    p = np.asarray(guide, dtype=float)
    w = np.broadcast_to(np.asarray(width, dtype=float), (len(p),))
    if count < 1 or clusters < 1 or not 0 <= tip_spread < 1 or not 0 <= flyaway <= 1:
        raise ValueError("invalid distribution")
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("invalid lock width")
    t = _unit(np.gradient(p, axis=0))
    a = np.zeros_like(t)
    a[0] = _unit(np.cross(t[0], np.eye(3)[np.argmin(np.abs(t[0]))]))
    for i in range(1, len(t)):
        a[i] = _unit(a[i - 1] - t[i] * np.dot(t[i], a[i - 1]))
    rng = np.random.default_rng(seed)
    group = rng.integers(clusters, size=count)
    u = np.linspace(0.0, 1.0, len(p))[None, :, None]
    centers = rng.normal(size=(clusters, 1, 2)) * 0.49
    waves = np.sin(u * 5 + rng.uniform(0, 6.28, (clusters, 1, 2))) * 0.32
    spread = np.where(rng.random((count, 1, 1)) < flyaway, 0.85, 0.15)
    offset = (centers + waves)[group] + spread * (
        rng.normal(size=(count, 1, 2)) + u * rng.normal(size=(count, 1, 2))
    )
    paths = p + w[None, :, None] * (
        a * offset[:, :, :1] + np.cross(t, a) * offset[:, :, 1:]
    )
    if tip_spread == 0:
        return paths
    fraction = 1 - tip_spread * rng.random((count, 1))
    index = fraction * np.arange(len(p))
    lo = np.minimum(index.astype(int), len(p) - 2)
    row = np.arange(count)[:, None]
    return paths[row, lo] + (index - lo)[:, :, None] * (
        paths[row, lo + 1] - paths[row, lo]
    )


def resample_guide(points, samples=48):
    """Arc-length resample a guide through its control points.

    Uses cubic Hermite interpolation with chord-length tangents, then
    interpolates uniformly by arc length.  End points are preserved exactly.
    """
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError("Expected finite Kx3 guide points")
    if not isinstance(samples, (int, np.integer)) or samples < 2:
        raise ValueError("samples must be an integer >= 2")
    keep = np.ones(len(p), dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-12
    p = p[keep]
    if len(p) < 2:
        raise ValueError("Guide has no non-degenerate segment")
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    t = np.concatenate([[0.0], np.cumsum(seg)])
    t /= t[-1]
    dt = np.diff(t)
    tangent = np.empty_like(p)
    tangent[1:-1] = (p[2:] - p[:-2]) / (t[2:] - t[:-2])[:, None]
    tangent[0] = (p[1] - p[0]) / dt[0]
    tangent[-1] = (p[-1] - p[-2]) / dt[-1]
    dense = []
    for i in range(len(p) - 1):
        u = np.linspace(0.0, 1.0, 24, endpoint=(i == len(p) - 2))[:, None]
        h00 = 2 * u**3 - 3 * u**2 + 1
        h10 = u**3 - 2 * u**2 + u
        h01 = -2 * u**3 + 3 * u**2
        h11 = u**3 - u**2
        dense.append(
            h00 * p[i]
            + h10 * dt[i] * tangent[i]
            + h01 * p[i + 1]
            + h11 * dt[i] * tangent[i + 1]
        )
    dense = np.concatenate(dense, axis=0)
    dense = dense[np.concatenate([[True], np.linalg.norm(np.diff(dense, axis=0), axis=1) > 1e-12])]
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))])
    if arc[-1] <= 0:
        raise ValueError("Guide has zero length")
    target = np.linspace(0.0, arc[-1], samples)
    out = np.empty((samples, 3), dtype=float)
    for axis in range(3):
        out[:, axis] = np.interp(target, arc, dense[:, axis])
    return out


def lock_width(samples, half_width, *, root=0.72, tip=0.14, full=0.35, fall=0.55):
    """Width profile: root fan, widest mid-lock, pinched tip."""
    if (
        not isinstance(samples, (int, np.integer))
        or samples < 2
        or not 0 < root <= 1
        or not 0 < tip <= 1
        or not 0 < full < fall < 1
        or half_width < 0
    ):
        raise ValueError("Invalid lock width profile")
    u = np.linspace(0.0, 1.0, samples)

    def smooth(a, b):
        x = np.clip((u - a) / (b - a), 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    profile = (root + (1.0 - root) * smooth(0.0, full)) * (
        1.0 - (1.0 - tip) * smooth(fall, 1.0)
    )
    return float(half_width) * profile


def lock_bundle(
    guide,
    count,
    half_width,
    *,
    samples=48,
    clusters=4,
    flyaway=0.05,
    tip_spread=0.08,
    seed=0,
    waves=(),
    wave_start=0.40,
    wave_rise=0.35,
    root_radius=0.00056,
    tip_ratio=0.18,
    radius_jitter=0.16,
    rebind=None,
):
    """Scatter a coherent, tapered lock around one centre line.

    Parameters are in the caller's local units.  ``guide`` is a root-to-tip
    control polyline (Kx3).  ``half_width`` is the half-width at the widest
    point; the profile is pinched at the tip.  ``waves`` is a sequence of
    ``(wavelength, amplitude, correlation_length)`` for ``curl_layers``.
    ``rebind``, when supplied, receives ``paths`` and must return paths with the
    roots fitted to the target skin.  Roots are never moved by the wave pass.
    """
    g = resample_guide(guide, samples)
    if count < 1 or half_width <= 0 or not 0 <= flyaway <= 1 or not 0 <= tip_spread < 1:
        raise ValueError("Invalid lock bundle scale")
    width = lock_width(samples, half_width)
    paths = _scatter_lock(
        g,
        width,
        count,
        seed=seed,
        clusters=clusters,
        flyaway=flyaway,
        tip_spread=tip_spread,
    )
    if rebind is not None:
        paths = np.asarray(rebind(paths), dtype=float)
        if paths.shape != (count, samples, 3):
            raise ValueError("rebind changed the strand shape")
    if waves:
        u = np.linspace(0.0, 1.0, samples)

        def smooth(a, b):
            x = np.clip((u - a) / (b - a), 0.0, 1.0)
            return x * x * (3.0 - 2.0 * x)

        envelope = smooth(wave_start, min(1.0, wave_start + wave_rise))
        paths = curl_layers(paths, list(waves), envelope=envelope, seed=int(seed) + 17)
    rng = np.random.default_rng(int(seed) + 101)
    root = root_radius * rng.uniform(1.0 - radius_jitter, 1.0 + radius_jitter, count)
    u = np.linspace(0.0, 1.0, samples)[None, :]
    radii = root[:, None] * (1.0 - (1.0 - tip_ratio) * u**2.4)
    return {"guide": g, "paths": paths, "radii": radii, "width": width}
