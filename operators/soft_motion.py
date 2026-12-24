"""Pose-driven tissue correctives in a common rest space. No Blender dependency."""

import numpy as np
from .pose_fit import bulge
from .freeform import unit


def smooth(a, b, x):
    if np.any(np.equal(a, b)):
        raise ValueError("Empty range")
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def glide(anchor, center, radii, tangent):
    """Translate along a ribcage ellipsoid, preserving the anchor's scaled radius.
    The tangent is a displacement in the local thorax frame. Supports batches.
    """
    a, c, r, d = (np.asarray(v, float) for v in (anchor, center, radii, tangent))
    if (
        any(v.shape != (3,) for v in (a, c, r))
        or d.shape[-1:] != (3,)
        or (r <= 0).any()
        or not all(np.isfinite(v).all() for v in (a, c, r, d))
    ):
        raise ValueError("Invalid glide")
    p = (a - c) / r
    length = np.linalg.norm(p)
    n = unit(p)
    v = d / r
    v -= np.sum(v * n, axis=-1, keepdims=True) * n
    t = np.linalg.norm(v, axis=-1, keepdims=True) / length
    return r * ((np.cos(t) - 1) * p + np.sinc(t / np.pi) * v)


def activation(start, end, rest_length, *, shortening=0.19, drive=0):
    """Fiber length response with optional independent isometric activation."""
    if (
        not np.isfinite([rest_length, shortening]).all()
        or min(rest_length, shortening) <= 0
    ):
        raise ValueError("Invalid fiber length or shortening")
    length = np.linalg.norm(np.asarray(end, float) - np.asarray(start, float), axis=-1)
    if not np.isfinite(length).all() or not np.isfinite(drive).all():
        raise ValueError("Invalid anchors")
    return np.clip((1 - length / rest_length) / shortening + np.asarray(drive), 0, 1)


def lag(samples, *, fps=24, frequency=4, damping=0.85, steps=5):
    """Damped follower for distributed tissue/garment lag. Exact first sample."""
    x = np.asarray(samples, float)
    if (
        x.ndim == 0
        or not len(x)
        or not np.isfinite(x).all()
        or not np.isfinite([fps, frequency, damping, steps]).all()
        or min(fps, frequency, steps) <= 0
        or damping < 0
        or int(steps) != steps
    ):
        raise ValueError("Invalid trajectory")
    out = np.empty_like(x)
    out[0] = x[0]
    v = np.zeros_like(x[0])
    w = 2 * np.pi * frequency
    dt = 1 / (fps * steps)
    for i in range(1, len(x)):
        y = out[i - 1]
        for j in range(int(steps)):
            target = x[i - 1] + (x[i] - x[i - 1]) * (j + 1) / steps
            v = (v + dt * w * w * (target - y)) / (
                1 + 2 * dt * damping * w + (dt * w) ** 2
            )
            y = y + v * dt
        out[i] = y
    return out


def reshape_section(points, stations, *, fade, source_center):
    """Refit a tubular part while retaining the boundary and UVs of the source.
    Rows: height, center x/y, lateral and depth radius. Rest space Z up.
    """
    p = np.array(points, float, copy=True)
    t = np.asarray(stations, float)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or t.ndim != 2
        or t.shape[1] != 5
        or len(t) < 2
        or (np.diff(t[:, 0]) <= 0).any()
        or (t[:, 3:] <= 0).any()
        or not np.isfinite(p).all()
        or not np.isfinite(t).all()
    ):
        raise ValueError("Invalid section")
    xy = p[:, :2] - np.broadcast_to(source_center, p[:, :2].shape)
    length = np.linalg.norm(xy, axis=1, keepdims=True)
    center = np.array([np.interp(p[:, 2], t[:, 0], c) for c in t[:, 1:].T]).T
    desired = center[:, :2] + xy / np.maximum(length, 1e-8) * center[:, 2:]
    mix = (1 - smooth(*fade, p[:, 2]))[:, None] * smooth(0.001, 0.012, length)
    p[:, :2] += mix * (desired - p[:, :2])
    return p


def fit_depth(points, u, v, depth, mask, *, axes=(0, 2, 1), mirror=False):
    """Refit one visible patch to a monotone cubic section grid in local space.

    Input axes give lateral, height, depth. The caller separates front/back and
    limbs via mask. Preserve tangential coordinates and all points off the grid.
    """
    from scipy.interpolate import RegularGridInterpolator

    p, u, v, z = map(lambda x: np.asarray(x, float), (points, u, v, depth))
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or sorted(axes) != [0, 1, 2]
        or u.ndim != 1
        or v.ndim != 1
        or min(len(u), len(v)) < 4
        or z.shape != (len(v), len(u))
        or (np.diff(u) <= 0).any()
        or (np.diff(v) <= 0).any()
        or not all(np.isfinite(a).all() for a in (p, u, v, z))
    ):
        raise ValueError("Invalid depth chart or axes")
    mix = np.broadcast_to(np.asarray(mask, float), (len(p),))
    if not np.isfinite(mix).all() or (mix < 0).any() or (mix > 1).any():
        raise ValueError("Expected a zero-to-one patch mask")
    x, y, h = p[:, axes].T
    if mirror:
        x = np.abs(x)
    active = (mix > 0) & (x >= u[0]) & (x <= u[-1]) & (y >= v[0]) & (y <= v[-1])
    result = p.copy()
    if active.any():
        model = RegularGridInterpolator((v, u), z, method="pchip")
        result[active, axes[2]] += mix[active] * (
            model((y[active], x[active])) - h[active]
        )
    return result


def fiber(points, start, end, normal, *, width, height, depth, center=0.5, spread=0.43):
    """Rest-space relief following a muscle path, with a finite transverse footprint.
    Width controls surface spread, depth is the allowed distance from the fiber plane.
    """
    p = np.asarray(points, float)
    a = np.asarray(start, float)
    b = np.asarray(end, float)
    axis = unit(b - a)
    n = unit(np.asarray(normal, float) - np.dot(normal, axis) * axis)
    if (
        min(width, depth, spread) <= 0
        or not np.isfinite([width, height, depth, center, spread]).all()
    ):
        raise ValueError("Invalid muscle profile")
    off = p - a
    t = off @ axis / np.linalg.norm(b - a)
    side = off @ np.cross(axis, n)
    weight = np.exp(-((side / width) ** 2 + ((t - center) / spread) ** 2))
    weight *= np.sin(np.pi * np.clip(t, 0, 1)) ** 1.35 * (
        1 - smooth(0.5, 1, abs(off @ n) / depth)
    )
    return weight[:, None] * height * n


def shortening_field(points, a, b, normal, *, radius, amount, contract_fn=None):
    """Combine the existing radial bulge and optional tissue.contract axial response."""
    if radius <= 0 or not 0 <= amount < radius:
        raise ValueError("Invalid bulge")
    out = bulge(points, a, b, radius=radius, amount=amount, side=normal)
    if contract_fn is not None:
        delta = np.asarray(b) - a
        size = np.linalg.norm(delta)
        out += contract_fn(
            points,
            np.asarray(a) + 0.5 * delta,
            delta,
            normal,
            (size * 0.62, radius, radius),
            min(0.28, 1.8 * amount / radius),
        )[0]
    return out


def section_blend(coordinates, stations):
    """Adjacent station and smoothstep fraction for both binding and cloth guides."""
    z, h = np.asarray(coordinates, float), np.asarray(stations, float)
    if (
        h.ndim != 1
        or len(h) < 2
        or np.any(np.diff(h) <= 0)
        or not np.isfinite(h).all()
        or not np.isfinite(z).all()
    ):
        raise ValueError("Invalid section stations")
    ix = np.clip(np.searchsorted(h, z) - 1, 0, len(h) - 2)
    return ix, smooth(h[ix], h[ix + 1], z)


def mode_arrays(modes, vertices):
    """Shared layout for rest-space shape fields and their time coefficients."""
    if not modes:
        raise ValueError("No deformation modes")
    shapes, tracks = zip(*modes.values())
    p, w = np.asarray(shapes, float), np.asarray(tracks, float)
    if (
        p.shape != (len(modes), vertices, 3)
        or w.ndim != 2
        or w.shape[0] != len(modes)
        or not w.shape[1]
        or not np.isfinite(p).all()
        or not np.isfinite(w).all()
    ):
        raise ValueError("Mode shape mismatch")
    return p, w


def skin(points, matrices, weights, *, modes=None):
    """Apply a single palette or Body.transforms clip to rest vertices.
    Optional muscle or layered modes deform the rest mesh before joint motion.
    """
    p, m, w = (np.asarray(v, float) for v in (points, matrices, weights))
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or m.ndim not in (3, 4)
        or m.shape[-2:] != (4, 4)
        or not len(m)
        or w.shape != (len(p), m.shape[-3])
        or not all(np.isfinite(v).all() for v in (p, m, w))
        or (w < 0).any()
        or (w.sum(1) <= 0).any()
    ):
        raise ValueError("Invalid skin")
    w = w / w.sum(1, keepdims=True)
    out = np.zeros((*m.shape[:-3], *p.shape))
    if modes:
        shapes, tracks = mode_arrays(modes, len(p))
        if m.ndim != 4 or tracks.shape[1] != len(m):
            raise ValueError("Expected one coefficient per pose")
    for j in range(w.shape[1]):
        i = w[:, j] > 0
        if not i.any():
            continue
        rest = p[i]
        if modes:
            rest = rest + np.einsum("kt,kvc->tvc", tracks, shapes[:, i], optimize=True)
        rot = m[..., j, :3, :3]
        out[..., i, :] += w[i, j, None] * (
            rest @ rot.swapaxes(-1, -2) + m[..., j, None, :3, 3]
        )
    return out
