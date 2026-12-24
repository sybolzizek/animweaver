"""Moving supports sampled from inner cloth and deforming limbs."""

import numpy as np


def ring_proxies(rings, stride=1, quantile=1.0):
    """Spheres enclosing sampled rings. Use spacing smaller than radius for contact."""
    x = np.asarray(rings, float)
    if (
        x.ndim != 4
        or not x.size
        or x.shape[-1] != 3
        or not np.isfinite(x).all()
        or not isinstance(stride, int)
        or stride < 1
        or not 0 < quantile <= 1
    ):
        raise ValueError("Expected finite TxMxNx3 rings, positive stride and quantile")
    ids = np.unique(np.r_[np.arange(0, x.shape[1], stride), x.shape[1] - 1])
    section = x[:, ids]
    center = section.mean(2)
    r = np.quantile(
        np.linalg.norm(section - center[:, :, None], axis=3), quantile, axis=2
    )
    return np.dstack((center, r))


def limb_proxies(surface, a, b, stations, radii, *, band=0.015, limit=0.12):
    """Measure skin in joint-local slices. Bound the effect of other nearby surfaces."""
    v, a, b, h, r = map(
        lambda x: np.asarray(x, float), (surface, a, b, stations, radii)
    )
    if (
        v.ndim != 3
        or not v.size
        or v.shape[2] != 3
        or a.shape != b.shape
        or a.shape != (len(v), 3)
        or h.ndim != 1
        or not len(h)
        or h.shape != r.shape
        or (r <= 0).any()
        or not all(np.isfinite(x).all() for x in (v, a, b, h, r, band, limit))
        or not 0 <= limit < 1
        or band <= 0
    ):
        raise ValueError("Invalid surface or sections")
    length = np.linalg.norm(b - a, axis=1, keepdims=True)
    if (length < 1e-8).any():
        raise ValueError("Collapsed limb")
    u = (b - a) / length
    d = v - a[:, None]
    depth = np.einsum("tni,ti->tn", d, u)
    dist = np.linalg.norm(d - depth[:, :, None] * u[:, None], axis=2)
    out = []
    for t, rad in zip(h, r):
        mask = (
            (np.abs(depth - length * t) < band)
            & (dist < 1.35 * rad)
            & (dist > 0.55 * rad)
        )
        values = np.array(
            [
                np.quantile(row[m], 0.75) if m.sum() >= 4 else rad
                for row, m in zip(dist, mask)
            ]
        )
        values = np.clip(values, (1 - limit) * rad, (1 + limit) * rad)
        values[1:-1] = 0.25 * (values[:-2] + 2 * values[1:-1] + values[2:])
        out.append(np.column_stack((a + (b - a) * t, values)))
    return np.stack(out, axis=1)


def articulated_loft(joints, outward, front, stations, *, inset=0.085, overlap=0.064):
    """Bound sleeve axes to the shoulder/elbow path. No linear extrapolation of the humerus.
    joints is Tx3x3, outward and front are Tx3 thorax directions. Returns center and two
    unit radial directions at stations 0 (inside torso) to 1 (forearm overlap).
    """
    p, x, y, t = map(lambda a: np.asarray(a, float), (joints, outward, front, stations))
    if (
        p.ndim != 3
        or p.shape[1:] != (3, 3)
        or x.shape != y.shape
        or x.shape != (len(p), 3)
        or not len(p)
        or t.ndim != 1
        or len(t) < 2
        or t[0] != 0
        or t[-1] != 1
        or np.any(np.diff(t) <= 0)
        or min(inset, overlap) <= 0
        or not all(np.isfinite(q).all() for q in (p, x, y, t, inset, overlap))
    ):
        raise ValueError("Invalid attachment frames")

    def unit(a):
        lengths = np.linalg.norm(a, axis=-1, keepdims=True)
        if np.any(lengths < 1e-7):
            raise ValueError("Degenerate attachment")
        return a / lengths

    a, e, w = p.transpose(1, 0, 2)
    x = unit(x)
    y = unit(y - x * np.sum(y * x, axis=1, keepdims=True))
    u = unit(e - a)
    f = unit(w - e)
    # Rounded polyline with non-negative, partition-of-unity basis on both bends.
    s = t[None, :, None]

    def blend(z):
        return np.clip(z, 0, 1)

    k = blend(s / 0.45)
    end = blend((s - 0.65) / 0.35)
    lead = (a - inset * x)[:, None]
    bot = (e + overlap * f)[:, None]
    c = a[:, None] + (e - a)[:, None] * ((s - 0.225) / 0.60)
    start_curve = (
        lead * (1 - k) ** 2
        + 2 * (1 - k) * k * a[:, None]
        + k**2 * (a + 0.375 * (e - a))[:, None]
    )
    end_curve = (
        (e - (0.175 / 0.60) * (e - a))[:, None] * (1 - end) ** 2
        + 2 * (1 - end) * end * e[:, None]
        + end**2 * bot
    )
    c = np.where(s < 0.45, start_curve, np.where(s > 0.65, end_curve, c))
    tangent = unit((1 - k) * x[:, None] + (k - end) * u[:, None] + end * f[:, None])
    # Minimal rotation of a material direction, including out-of-plane poses.
    axis = np.empty_like(c)
    axis[:, 0] = y
    for i in range(1, len(t)):
        prev, cur = tangent[:, i - 1], tangent[:, i]
        denom = 1 + np.sum(prev * cur, axis=1, keepdims=True)
        if (denom < 1.0e-7).any():
            raise ValueError("Reversed tangent")
        axis[:, i] = unit(
            axis[:, i - 1]
            - (prev + cur) * np.sum(axis[:, i - 1] * cur, axis=1, keepdims=True) / denom
        )
    return c, axis, np.cross(tangent, axis)


def front_clearance(grid, layer, *, gap=0.006):
    """Project a loose layer outward along -Y against the front envelope of a periodic textile.
    Both inputs are world-space TxNxMx3. Does not wrap behind silhouette or resolve self-contact.
    """
    from mathutils.bvhtree import BVHTree

    g, r = map(lambda a: np.asarray(a, float), (grid, layer))
    if (
        g.ndim != 4
        or min(g.shape[:3]) < 1
        or g.shape[1] < 3
        or g.shape[2] < 2
        or g.shape[-1] != 3
        or r.ndim != 4
        or len(g) != len(r)
        or r.shape[-1] != 3
        or gap < 0
        or not all(np.isfinite(v).all() for v in (g, r, gap))
    ):
        raise ValueError("Invalid support or layer")
    ids = np.arange(np.prod(g.shape[1:3])).reshape(g.shape[1:3])
    nxt = np.roll(ids, -1, 0)
    polys = (
        np.stack([ids[:, :-1], ids[:, 1:], nxt[:, 1:], nxt[:, :-1]], axis=-1)
        .reshape(-1, 4)
        .tolist()
    )
    q = r.copy()
    for j, points in enumerate(g):
        tree = BVHTree.FromPolygons(points.reshape(-1, 3).tolist(), polys)
        base = points[:, :, 1].min() - max(gap, 0.001)
        shift = np.zeros(q[j].shape[:2])
        for idx in np.ndindex(shift.shape):
            x, y, z = q[j][idx]
            hit = tree.ray_cast((x, base, z), (0, 1, 0))[0]
            if hit is not None:
                shift[idx] = max(0, y - hit.y + gap)
        # Extend the correction across the strip without erasing existing wrinkles.
        for _ in range(8):
            pad = np.pad(shift, 1, mode="edge")
            shift = np.maximum(
                shift,
                0.25
                * (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]),
            )
        q[j, :, :, 1] -= shift
    return q
