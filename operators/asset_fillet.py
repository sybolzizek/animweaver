"""Closed cubic trims and curvature-adaptive, tangent-continuous panel meshing."""

import numpy as np
import cv2 as cv
from scipy.interpolate import CubicSpline, BSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import Delaunay, cKDTree
from .asset_mechanical import rim
from .freeform import unit


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def trim(xy, edges, width, tol):
    """Periodic arc-length fit. Bound the chord error and local offset strain."""
    nxt = dict(edges)
    if len(nxt) != len(edges):
        raise ValueError("branched rim")
    i = edges[0, 0]
    order = []
    while i in nxt:
        order.append(i)
        i = nxt.pop(i)
    if nxt or i != order[0]:
        raise ValueError("one closed trim required")
    loop = xy[order]
    if cross(loop, np.roll(loop, -1, 0)).sum() < 0:
        loop = loop[::-1]
    loop = np.vstack([loop, loop[0]])
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(loop, axis=0), axis=1))]
    n = max(64, int(np.ceil(arc[-1] / tol)))
    t = np.linspace(0, arc[-1], n + 1)
    samples = np.stack([np.interp(t[:-1], arc, v) for v in loop.T], axis=1)
    smooth = gaussian_filter1d(samples, 1.35 * width / t[1], axis=0, mode="wrap")
    curve = CubicSpline(t, np.vstack([smooth, smooth[0]]), bc_type="periodic")
    v = curve(t, 1)
    k = abs(cross(v, curve(t, 2))) / np.maximum(1e-10, np.linalg.norm(v, axis=1) ** 3)
    speed = np.linalg.norm(v, axis=1)
    density = speed / np.clip(np.sqrt(8 * tol / np.maximum(k, 1e-9)), 2 * tol, width)
    count = np.r_[0, np.cumsum(0.5 * (density[:-1] + density[1:]) * t[1])]
    params = np.interp(
        np.linspace(0, count[-1], max(12, int(np.ceil(count[-1]))), endpoint=False),
        count,
        t,
    )
    tangent = unit(curve(params, 1))
    out = tangent[:, ::-1] * [1, -1]
    safe = min(width, 0.64 / max(k.max(), 1e-10))
    return curve(params) - 0.55 * safe * out, out, safe


def sheet(xy, z, pitch):
    """Robust tensor cubic B-splines with second-difference fairness."""
    spl = []
    for x in xy.T:
        knots = np.linspace(
            x.min() - pitch, x.max() + pitch, int(np.ceil(np.ptp(x) / pitch)) + 3
        )
        knots = np.r_[[knots[0]] * 3, knots, [knots[-1]] * 3]
        spl.append(BSpline(knots, np.eye(len(knots) - 4), 3))

    def basis(p, dx=0, dy=0):
        return spl[0](p[:, 0], dx), spl[1](p[:, 1], dy)

    a, b = basis(xy)
    M = (a[:, :, None] * b[:, None, :]).reshape(len(xy), -1)
    u, v = np.eye(a.shape[1]), np.eye(b.shape[1])
    D = np.vstack(
        [np.kron(np.diff(u, 2, axis=0), v), np.kron(u, np.diff(v, 2, axis=0))]
    )
    w = np.ones(len(z))
    for _ in range(4):
        c = np.linalg.solve(
            (M.T * w) @ M + 0.055 * D.T @ D + 1e-9 * np.eye(M.shape[1]), M.T @ (w * z)
        )
        err = abs(M @ c - z)
        w = 1 / np.sqrt(1 + (err / max(pitch * 0.04, 2 * np.median(err))) ** 2)
    C = c.reshape(len(u), len(v))

    def evaluate(p, dx=0, dy=0):
        a, b = basis(p, dx, dy)
        return ((a @ C) * b).sum(1)

    return evaluate


def interior(border, h, pitch, tol):
    """Refine the face in regions with higher normal variation."""
    tree = cKDTree(border)
    outline = border.astype("f")
    xy = border
    step = pitch
    for level in range(3):
        x, y = np.mgrid[
            border[:, 0].min() : border[:, 0].max() : step,
            border[:, 1].min() : border[:, 1].max() : step,
        ]
        p = np.c_[x.ravel(), y.ravel()]
        near = tree.query(p)[0]
        p = p[(near > pitch * 0.62) & (cKDTree(xy).query(p)[0] > step * 0.69)]
        p = (
            p[[cv.pointPolygonTest(outline, tuple(q), False) > 0 for q in p]]
            if len(p)
            else p
        )
        if level and len(p):
            k = abs(h(p, 2, 0)) + abs(h(p, 0, 2)) + 2 * abs(h(p, 1, 1))
            p = p[k * step**2 > 2 * tol]
        xy = np.vstack([xy, p])
        step *= 0.5
    # Keep triangles reachable from the left side of the oriented trim.
    # Centroid classification loses near-collinear rim triangles in float32.
    tri = Delaunay(xy)
    f = tri.simplices
    n = len(border)
    a, b = np.roll(f, -1, axis=1), np.roll(f, -2, axis=1)
    forward = (a < n) & (b == (a + 1) % n)
    backward = (b < n) & (a == (b + 1) % n)
    links = tri.neighbors.copy()
    links[forward | backward] = -1
    used = np.zeros(len(f), bool)
    stack = list(np.flatnonzero(forward.any(1)))
    while stack:
        i = stack.pop()
        if used[i]:
            continue
        used[i] = True
        stack.extend(j for j in links[i] if j >= 0 and not used[j])
    f = f[used]
    e = rim(f, len(xy))
    if set(zip(range(len(border)), np.roll(np.arange(len(border)), -1))) != set(
        map(tuple, e)
    ):
        raise ValueError("unresolved trim: preserve source")
    return xy, f


def panel(p, f, uv, view, *, thickness, width, tol, segments=8):
    if not 0 < tol < width / 2 or not 0 < width < thickness / 2 or segments < 3:
        raise ValueError("invalid profile")
    n = len(p) // 2
    axes = np.vstack(
        [
            view.camera[0, :3] / view.scale[0],
            -view.camera[1, :3] / view.scale[1],
            view.axis,
        ]
    )
    local = p[:n] @ axes.T
    xy = local[:, :2]
    border, out, r = trim(xy, rim(f, n), width, tol)
    h = sheet(xy, local[:, 2], max(thickness * 1.6, width * 5))
    # Retain clearance over the measured carrier without copying its step noise.
    lift = np.clip(np.percentile(local[:, 2] - h(xy), 88), 0, 0.35 * thickness)
    xy2, face = interior(border, h, width, tol)
    count = len(border)
    uvmap = np.linalg.lstsq(np.c_[xy, np.ones(n)], uv[:n], rcond=None)[0]

    def xyz(q, d):
        return np.c_[q, h(q) + lift + d]

    def normal(q):
        return np.c_[-h(q, 1, 0), -h(q, 0, 1), np.ones(len(q))]

    verts = [xyz(xy2, 0), xyz(xy2, -thickness)]
    normals = [normal(xy2), -normal(xy2)]
    faces = [face, face[:, ::-1] + len(xy2)]
    material = [np.zeros(len(face) * 2, int)]
    prev = np.arange(count)

    def join(row):
        nonlocal prev
        a, b, c, d = prev, row, np.roll(row, -1), np.roll(prev, -1)
        faces.extend([np.c_[a, b, c], np.c_[a, c, d]])
        material.append(np.ones(2 * count, int))
        prev = row

    for back in (False, True):
        for a in np.linspace(0, np.pi / 2, segments + 1)[1:][:: (-1 if back else 1)]:
            q = border + r * np.sin(a) * out
            sign = -1 if back else 1
            z = (-thickness if back else 0) + sign * r * (np.cos(a) - 1)
            join(np.arange(count) + sum(map(len, verts)))
            verts.append(xyz(q, z))
            normals.append(
                sign * np.cos(a) * normal(q) + np.sin(a) * np.c_[out, np.zeros(count)]
            )
    join(np.arange(count) + len(xy2))
    local = np.vstack(verts)
    t = np.vstack(faces)
    a, b, c = local[t].transpose(1, 0, 2)
    field = unit(np.vstack(normals))
    if (np.einsum("ij,ij->i", np.cross(b - a, c - a), field[t].sum(1)) <= 0).any():
        raise ValueError("folded chart")
    tex = np.c_[local[:, :2], np.ones(len(local))] @ uvmap
    return dict(
        p=local @ axes,
        f=t,
        uv=tex,
        normals=field @ axes,
        material=np.concatenate(material),
    ), dict(
        rings=2 * segments,
        stations=count,
        vertices=len(local),
        faces=len(t),
        radius=r,
        lift=lift,
    )


def seat(child, parent, view, clearance):
    """Lift a chart as one piece to preserve its fitted derivatives over the parent."""
    from .reference_shape import zbuffer

    if not np.isfinite(clearance) or clearance < 0:
        raise ValueError("invalid clearance")
    p = child["p"]
    front = np.unique(child["f"][child["material"] == 0])
    front = front[: len(front) // 2]
    z = zbuffer(parent["p"], parent["f"], view)
    gap = p[front] @ view.axis - view.sample(z, p[front], fill=np.nan)
    if not np.isfinite(gap).any():
        raise ValueError("missing support")
    dz = max(0.0, clearance - np.nanmin(gap))
    thickness = (p[front] - p[front + len(front)]) @ view.axis
    if dz and np.nanmin(gap + dz - thickness) >= 0:
        raise ValueError("unseated back")
    return dict(child, p=p + dz * view.axis), float(dz)
