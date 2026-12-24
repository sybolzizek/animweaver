"""Construct radial skins and register editable assemblies in RGB turntables."""

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt
from scipy.spatial import cKDTree
from .asset_mechanical import matches, features


def radial_skin(points, origin, levels, angles, *, offset=0.0, symmetry=False):
    """Rebuild a star-shaped sector around local Z from irregular carrier samples."""
    q = np.asarray(points, float) - origin
    a, z = np.asarray(angles), np.asarray(levels)
    if (
        min(len(a), len(z)) < 4
        or not (np.diff(a) > 0).all()
        or not (np.diff(z) > 0).all()
    ):
        raise ValueError("need increasing section samples")
    t = np.arctan2(q[:, 0], q[:, 1])
    ok = (t >= a[0]) & (t <= a[-1]) & (q[:, 2] >= z[0]) & (q[:, 2] <= z[-1])
    if not ok.any():
        raise ValueError("empty sector")

    def bins(x, b):
        return np.searchsorted((b[1:] + b[:-1]) / 2, x[ok])

    r = np.zeros((len(z), len(a)))
    np.maximum.at(r, (bins(q[:, 2], z), bins(t, a)), np.linalg.norm(q[ok, :2], axis=1))
    r = r[
        tuple(
            distance_transform_edt(r == 0, return_distances=False, return_indices=True)
        )
    ]
    if symmetry:
        if not np.allclose(a, -a[::-1]):
            raise ValueError("asymmetric sector")
        r = (r + r[:, ::-1]) / 2
    r = gaussian_filter(r, (3, 5)) + offset
    p = (
        np.stack(
            [r * np.sin(a), r * np.cos(a), np.broadcast_to(z[:, None], r.shape)], -1
        )
        + origin
    )
    idx = np.arange(r.size).reshape(r.shape)[:-1, :-1].ravel()
    return p.reshape(-1, 3), idx[:, None] + [0, len(a), len(a) + 1, 1]


def register(parts, views, images, *, groups=None, radius=6, contact=5):
    """Joint point-to-edge ICP with shared component frames and interface springs.
    Radius/contact in pixels. Returns world transforms and graph diagnostics."""
    if (
        not parts
        or not views
        or len(views) != len(images)
        or radius <= 0
        or contact <= 0
    ):
        raise ValueError("invalid assembly")
    nodes = {}
    for name, p in parts.items():
        key = (groups or {}).get(name, name)
        if len(p) < 3 or not np.isfinite(p).all():
            raise ValueError(name)
        nodes.setdefault(key, []).append(p[:: max(1, len(p) // 60000)])
    keys = list(nodes)
    pts = [np.vstack(nodes[k]).astype(float) for k in keys]
    centers = [(p.min(0) + p.max(0)) / 2 for p in pts]
    span = [np.maximum(np.ptp(p, axis=0) / 2, 1e-6) for p in pts]
    n = len(keys) * 6
    unit = 1 / np.median([v.scale[0] for v in views])

    def block(i, p, d):
        return np.hstack([d, d * (p - centers[i]) / span[i]])

    trees = [cKDTree(p) for p in pts]
    links = []
    prior = np.eye(n) * 2
    for i, p in enumerate(pts):
        for j in range(i):
            dist, k = trees[j].query(p, distance_upper_bound=unit * contact)
            ids = np.flatnonzero(np.isfinite(dist))
            if not len(ids):
                continue
            links.append([keys[i], keys[j], len(ids)])
            for h in ids[np.linspace(0, len(ids) - 1, min(5, len(ids))).astype(int)]:
                row = np.zeros((3, n))
                row[:, 6 * i : 6 * i + 6] = block(i, p[h], np.eye(3))
                row[:, 6 * j : 6 * j + 6] = -block(j, pts[j][k[h]], np.eye(3))
                prior += row.T @ row * 2
    fields = [features(im) for im in images]
    x = np.zeros(n)

    def transform(i):
        t = x[i * 6 : i * 6 + 6] * unit
        scale = 1 + np.clip(t[3:] / span[i], -0.06, 0.06)
        m = np.diag([*scale, 1.0])
        m[:3, 3] = centers[i] * (1 - scale) + t[:3]
        return m

    for step in range(3):
        hess = prior.copy()
        rhs = -prior @ x
        moved = [
            p @ m[:3, :3] + m[:3, 3] for i, p in enumerate(pts) for m in [transform(i)]
        ]
        counts = dict.fromkeys(keys, 0)
        for v, field in zip(views, fields):
            depth = np.full(v.mask.shape, -1e6, "f")
            outlines = []
            for p in moved:
                xy = np.rint(v.pixels(p)).astype("i")
                good = ((xy >= 0) & (xy < v.mask.shape[::-1])).all(1)
                u, w = xy[good].T
                np.maximum.at(depth, (w, u), p[good] @ v.axis)
                ids = cv.convexHull(v.pixels(p).astype("f"), returnPoints=False).ravel()
                outlines.append(np.c_[ids, np.roll(ids, -1)])
            depth = cv.dilate(depth, np.ones((3, 3), "uint8"))
            for i, e in enumerate(outlines):
                fit = matches(moved[i], e, v, field, depth, radius)
                if fit is None:
                    continue
                ok, normal, b = fit
                A = block(i, pts[i][e[ok]].mean(1), normal @ v.camera[:, :3] * unit)
                weight = 1 / np.sqrt(1 + (b / 2) ** 2)
                sl = slice(6 * i, 6 * i + 6)
                hess[sl, sl] += A.T @ (weight[:, None] * A)
                rhs[sl] += A.T @ (weight * b)
                counts[keys[i]] += len(b)
        x = np.clip(x + np.linalg.solve(hess, rhs), -radius, radius)
        for i, s in enumerate(span):
            x[6 * i + 3 : 6 * i + 6] = np.clip(
                x[6 * i + 3 : 6 * i + 6], -0.06 * s / unit, 0.06 * s / unit
            )
    return {k: transform(i) for i, k in enumerate(keys)}, dict(
        contacts=links, observations=counts, parameters=n
    )


def bed_sector(points, grid, origin, clearance, *, outside=False, feather=0.04):
    """Seat interior carrier or exterior fittings on a regular radial skin."""
    from scipy.interpolate import RegularGridInterpolator

    if feather <= 0 or clearance < 0:
        raise ValueError("invalid clearance")
    g = np.asarray(grid) - origin
    a = np.arctan2(g[0, :, 0], g[0, :, 1])
    z = g[:, 0, 2]
    q = np.asarray(points, float) - origin
    u = np.arctan2(q[:, 0], q[:, 1])
    v = q[:, 2]
    radius = np.linalg.norm(q[:, :2], axis=1)
    r = RegularGridInterpolator(
        (z, a), np.linalg.norm(g[:, :, :2], axis=2), bounds_error=False, fill_value=0
    )((v, u))
    weight = np.clip(
        np.minimum.reduce([u - a[0], a[-1] - u, v - z[0], z[-1] - v]) / feather, 0, 1
    )
    delta = (
        np.maximum(r + clearance - radius, 0)
        if outside
        else np.minimum(r - clearance - radius, 0)
    )
    q[:, :2] *= (1 + weight * delta / np.maximum(radius, 1e-9))[:, None]
    return q + origin


def sector_exposure(parts, grid, origin):
    """Measure vertex exposure of mounted parts within a radial skin's domain."""
    from scipy.interpolate import RegularGridInterpolator

    g = np.asarray(grid) - origin
    a = np.arctan2(g[0, :, 0], g[0, :, 1])
    z = g[:, 0, 2]
    sample = RegularGridInterpolator(
        (z, a),
        np.linalg.norm(g[:, :, :2], axis=2),
        bounds_error=False,
        fill_value=np.nan,
    )
    out = {}
    for name, p in parts.items():
        q = np.asarray(p) - origin
        gap = np.linalg.norm(q[:, :2], axis=1) - sample(
            (q[:, 2], np.arctan2(q[:, 0], q[:, 1]))
        )
        gap = gap[np.isfinite(gap)]
        if len(gap):
            out[name] = dict(
                samples=len(gap),
                buried_fraction=float(np.mean(gap < 0)),
                clearance_quantiles=np.quantile(gap, [0.05, 0.5, 0.95]).tolist(),
            )
    return out
