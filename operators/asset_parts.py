"""Reconstruct independent closed reliefs on named, RGB-derived supports."""

import numpy as np
import cv2 as cv
from scipy import sparse
from scipy.spatial import Delaunay
from scipy.ndimage import distance_transform_edt
from .asset_intent import adjacency
from .reference_shape import zbuffer


def domain(mask, step):
    """Sample a mask boundary and triangulate its interior independently of the carrier."""
    if step < 1 or mask.ndim != 2:
        raise ValueError("invalid sampling")
    contours, _ = cv.findContours(
        mask.astype("uint8"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE
    )
    if len(contours) != 1:
        raise ValueError("one connected silhouette required")
    border = cv.approxPolyDP(contours[0], max(0.8, step * 0.32), True)[:, 0].astype(
        float
    )
    if len(border) < 3:
        raise ValueError("empty outline")
    ring = []
    for a, b in zip(border, np.roll(border, -1, axis=0)):
        ring.extend(
            np.linspace(
                a, b, int(np.ceil(np.linalg.norm(b - a) / step)), endpoint=False
            )
        )
    y, x = np.nonzero(distance_transform_edt(mask) > step * 0.68)
    use = (y % step == 0) & (x % step == 0)
    xy = np.vstack([ring, np.c_[x[use], y[use]]])
    f = Delaunay(xy).simplices
    contour = border.astype("f")
    keep = [cv.pointPolygonTest(contour, tuple(c), False) >= 0 for c in xy[f].mean(1)]
    legit = f[keep]
    # Pixel Y points downward. Reverse CCW image triangles to face the camera.
    f = legit[:, ::-1]
    f = f[np.abs(np.linalg.det(xy[f[:, 1:]] - xy[f[:, :1]])) > 1e-6]
    if not len(f):
        raise ValueError("undersampled mask")
    ids, inv = np.unique(f, return_inverse=True)
    return xy[ids], inv.reshape(-1, 3)


def close(front, f, axis, depth):
    n = len(front)
    edges = np.c_[f.ravel(), np.roll(f, -1, axis=1).ravel()]
    _, i, c = np.unique(
        np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True
    )
    a, b = edges[i[c == 1]].T
    if len(np.unique(a)) != len(a) or np.any(c > 2):
        raise ValueError("nonmanifold boundary")
    return np.vstack([front, front - depth * axis]), np.vstack(
        [f, f[:, ::-1] + n, np.c_[b, a, a + n], np.c_[b, a + n, b + n]]
    )


def fit(view, support, mask, *, step=4, thickness, embed=0, gap=0, bend=12):
    """Solve a bending energy with unilateral contact along calibrated image rays."""
    if (
        not np.isfinite([thickness, embed, gap, bend]).all()
        or not 0 <= embed < thickness
        or min(gap, bend) < 0
        or gap * embed
    ):
        raise ValueError("invalid fit")
    if mask.shape != support.shape or mask.shape != view.mask.shape:
        raise ValueError("registration mismatch")
    xy, f = domain(mask, step)
    x, y = np.rint(xy).astype(int).T
    z = support[y, x]
    valid = np.isfinite(z)
    if valid.sum() < 3:
        raise ValueError("no support")
    _, g = adjacency(xy, f)
    L = sparse.eye(len(xy)) - g
    target = np.where(valid, z + thickness - embed + gap, 0)
    A = (
        sparse.diags(valid.astype(float))
        + bend * (L.T @ L)
        + sparse.eye(len(xy)) * 1e-8
    )
    if not bend and not valid.all():
        raise ValueError("unsupported samples require bending")
    h = sparse.linalg.spsolve(A.tocsc(), target)
    # Projected gradient on a convex quadratic, lower bound prevents sinking
    # through the base, upper bound limits floating on embedded joints.
    low = np.where(valid, target, -np.inf)
    high = np.where(valid, target + embed, np.inf) if embed else np.inf
    rate = 1 / abs(A).sum(axis=1).max()
    for _ in range(100):
        h = np.clip(h - rate * (A @ h - target), low, high)
    front = (xy - view.camera[:, 3]) @ np.linalg.pinv(view.camera[:, :3]).T + h[
        :, None
    ] * view.axis
    p, t = close(front, f, view.axis, thickness)
    delta = h[valid] - z[valid] - thickness
    return (
        p,
        t,
        dict(
            samples=len(z),
            supported=int(valid.sum()),
            back_gap=np.percentile(delta, [0, 50, 100]).tolist(),
        ),
    )


def assemble(p, f, views, specs, masks):
    """Resolve a parent-first assembly. Children can use different cameras."""
    parts = {"root": (p, f)}
    cache = {}
    for spec in specs:
        name, parent, i = spec["name"], spec["on"], spec["view"]
        if name in parts or parent not in parts or not 0 <= i < len(views):
            raise ValueError("unknown support, camera or duplicate part")
        v = views[i]
        if (parent, i) not in cache:
            cache[parent, i] = zbuffer(*parts[parent], v)
        q, t, report = fit(v, cache[parent, i], masks[name], **spec["fit"])
        parts[name] = (q, t)
        uv = (v.pixels(q) + 0.5) / np.array(v.mask.shape[::-1])
        uv[:, 1] = 1 - uv[:, 1]
        yield q, t, uv, report
