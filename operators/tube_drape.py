"""Two sewn panels from a tracked, closed ring grid. No duplicated end column."""

import numpy as np
from .tailoring import Pattern
from .sewn_motion import solve, sample_grid


def split_grid(track, ease=1.0):
    g = np.asarray(track, float)
    if (
        g.ndim != 4
        or g.shape[-1] != 3
        or g.shape[2] % 2
        or min(g.shape[1:3]) < 4
        or ease <= 0
    ):
        raise ValueError("expected frames, rows, even columns, xyz")
    center = g[0].mean(1)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(center, axis=0), axis=1))] * ease
    pattern = Pattern()
    parts, guides = [], []
    half = g.shape[2] // 2
    for i in range(2):
        patch = np.take(g, np.arange(half + 1) + i * half, axis=2, mode="wrap")
        arc = np.linalg.norm(np.diff(patch[0], axis=1), axis=2).cumsum(1)
        x = np.c_[np.zeros(len(arc)), arc] - arc[:, -1:] / 2
        flat = np.stack([x, np.broadcast_to(length[:, None], x.shape)], 2)
        parts.append(pattern.panel(str(i), flat, patch[0]))
        guides.append(patch.reshape(len(g), -1, 3))
    for i in range(2):
        pattern.sew(parts[i][:, -1], parts[1 - i][:, 0])
    return pattern, parts, np.concatenate(guides, 1)


def drape(track, row_weights, colliders, *, ease=1.0, **material):
    pattern, parts, guides = split_grid(track, ease)
    w = np.zeros(pattern.count)
    for panel in parts:
        w[panel] = np.asarray(row_weights)[:, None]
    xyz, _, weld = solve(pattern, guides, w, colliders, **material)
    return xyz[:, weld[np.hstack([panel[:, :-1] for panel in parts])]], pattern


def transfer(delta, rows, columns, limit):
    """Sample physical offsets with periodic seams and a bounded trust radius."""
    if limit <= 0:
        raise ValueError("expected a positive transfer radius")
    x, y = np.meshgrid(np.arange(columns) / columns, np.linspace(0, 1, rows))
    v = sample_grid(delta.transpose(0, 2, 1, 3), x, y)
    return v * np.minimum(
        1, limit / np.maximum(1e-10, np.linalg.norm(v, axis=-1, keepdims=True))
    )


def wrinkle_delta(simulated, guide, radius, *, passes=8):
    """Remove slow drift and attenuate unreliable excursions before surface transfer."""
    a, b = np.asarray(simulated, float), np.asarray(guide, float)
    if (
        a.shape != b.shape
        or a.ndim != 4
        or a.shape[-1] != 3
        or radius <= 0
        or not np.isfinite(a - b).all()
    ):
        raise ValueError("expected matching finite tracked grids and positive radius")
    delta = a - b
    low = delta.copy()
    for _ in range(passes):
        low[:, 1:-1] = (low[:, :-2] + 2 * low[:, 1:-1] + low[:, 2:]) * 0.25
        low = (np.roll(low, 1, 2) + 2 * low + np.roll(low, -1, 2)) * 0.25
    return (delta - low) / (
        1 + (np.linalg.norm(delta, axis=-1, keepdims=True) / radius) ** 2
    )
