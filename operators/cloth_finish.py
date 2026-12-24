"""Refine sewn chart caches in material coordinates; no character-specific data."""

import numpy as np
from .worn_surface import panel_strain
from .tailoring import Pattern


def refine(x, n):
    """Interpolatory cubic. Edge evaluation depends only on its own row."""
    for axis in (0, 1):
        v = np.swapaxes(x, 0, axis)
        t = np.arange((len(v) - 1) * n + 1) / n
        i = t.astype(int)
        u = (t - i)[:, None, None]
        pad = np.concatenate(
            [2 * v[:1] - v[1:2], v, 2 * v[-1:] - v[-2:-1], 3 * v[-1:] - 2 * v[-2:-1]]
        )
        a, b, c, d = (pad[i + j] for j in range(4))
        x = np.swapaxes(
            b
            + 0.5
            * u
            * ((c - a) + u * ((2 * a - 5 * b + 4 * c - d) + u * (3 * (b - c) + d - a))),
            0,
            axis,
        )
    return x


def chart_finish(rest, posed, n=3, depth=0.0028):
    """Secondary compression relief in metres. Independent grain directions,
    gated by measured shortening and registered to paper, fading at seams."""
    if not isinstance(n, int) or n < 1 or depth < 0:
        raise ValueError("bad sampling or depth")
    xyz = refine(posed, n)
    uv = refine(rest, n)[..., :2]
    v, u = np.gradient(xyz, axis=(0, 1))
    norm = np.cross(v, u)
    norm /= np.maximum(1e-10, np.linalg.norm(norm, axis=-1, keepdims=True))
    relief = 0.0
    for axis in (0, 1):
        short = np.stack([-panel_strain(rest, posed, axis, k) for k in (1, 3)], -1)
        short = refine(short, n)
        i, j = uv[..., axis], uv[..., 1 - axis]
        # Use actual grain length even on rotated or tapered paper charts.
        arc = np.linalg.norm(np.diff(uv, axis=axis), axis=-1)
        x = np.cumsum(
            np.pad(arc, ((1, 0), (0, 0)) if axis == 0 else ((0, 0), (1, 0))), axis=axis
        )
        for k, wave in enumerate((0.030, 0.068)):
            a = np.clip((short[..., k] - 0.012) / 0.14, 0, 1)
            phase = (
                x * (2 * np.pi / wave)
                + 1.25 * np.sin(54 * i + 27 * j)
                + 0.65 * np.sin(73 * j - 19 * i)
            )
            relief += (
                depth * (0.38 if not k else 0.80) * a * a * (3 - 2 * a) * np.sin(phase)
            )
    r, c = np.indices(uv.shape[:2])
    fade = np.clip(
        np.minimum.reduce([r, c, len(r) - 1 - r, r.shape[1] - 1 - c]) / n, 0, 1
    )
    return xyz + norm * (relief * fade)[..., None]


def finish(pattern, cache, index, n=3, depth=0.0028):
    """Rebuild common boundary samples by edge identity, preserving UV islands."""
    if n < 1 or int(n) != n or not len(cache):
        raise ValueError("invalid refinement")
    out = Pattern()
    seen = {}
    charts = {}
    for key, (ids, rest, _, faces, _) in pattern.parts.items():
        flat = rest.reshape(*ids.shape, 3)
        uv = refine(flat, n)[..., :2]
        pts = refine(cache[0][index[ids]], n)
        grid = out.panel(key, uv, pts, flip=faces[0, 0] != ids[0, 0])
        charts[key] = (flat, index[ids], grid)
        for edge, sub in [
            (ids[0], grid[0]),
            (ids[-1], grid[-1]),
            (ids[:, 0], grid[:, 0]),
            (ids[:, -1], grid[:, -1]),
        ]:
            a = index[edge]
            for k, h in enumerate(sub):
                j, t = divmod(k, n)
                i = int(a[j])
                along = int(a[j + 1]) if t else i
                token = (i, along, t) if i <= along else (along, i, n - t)
                other = seen.setdefault(token, h)
                if other != h:
                    out.stitches.add((int(other), int(h)))
    flat, q, f, _, _ = out.arrays()
    _, faces, idx = out.join(q)
    frames = np.empty((len(cache), idx.max() + 1, 3), "f")
    for frame, p in zip(frames, cache):
        for rest, ids, grid in charts.values():
            frame[idx[grid]] = chart_finish(rest, p[ids], n, depth)
    return frames, faces, flat[f, :2], {k: idx[g] for k, (_, _, g) in charts.items()}


def fair_cache(points, faces, *, iterations=4, blend=0.43, temporal=0.16):
    """Remove mesh-scale chatter in a simulated cache. Keep free edges fixed."""
    if not 0 <= blend <= 1 or not 0 <= temporal <= 0.5 or iterations < 0:
        raise ValueError("Invalid filter")
    p = np.array(points, dtype=float, copy=True)
    f = np.asarray(faces)
    pairs = np.stack([f.ravel(), np.roll(f, 1, axis=1).ravel()], 1)
    edges, n = np.unique(np.sort(pairs, axis=1), axis=0, return_counts=True)
    lock = np.unique(edges[n == 1])
    i, j = np.vstack([edges, edges[:, ::-1]]).T
    degree = np.maximum(1, np.bincount(i, minlength=p.shape[1]))[:, None]
    for x in p:
        for _ in range(iterations):
            total = np.zeros_like(x)
            np.add.at(total, i, x[j])
            delta = (total / degree - x) * blend
            delta[lock] = 0
            x += delta
    p[1:-1] += temporal * (p[:-2] + p[2:] - 2 * p[1:-1])
    return p
