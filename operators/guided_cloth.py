"""Position-based dynamics for guided fabric grids. Units: metres and seconds."""

import numpy as np


def drape(
    guides,
    pins,
    *,
    capsules=None,
    contact=None,
    swept_contact=None,
    wrap=False,
    fps=24,
    steps=5,
    iterations=6,
    drag=3.0,
    follow=26.0,
    floor=0.01,
    gravity=(0, 0, -9.81),
):
    """Animated TxMxNx3 guide. Pin weights 0..1. Capsules TxKx7 [start,end,radius].
    swept_contact(t0,t1,old,current) resolves contact across each substep after
    projection. Structural, shear and second-neighbor constraints. No self collision.
    """
    g = np.asarray(guides, float)
    if (
        g.ndim != 4
        or g.shape[-1] != 3
        or min(g.shape[:3]) < 2
        or not np.isfinite(g).all()
        or min(fps, steps, iterations) <= 0
        or min(drag, follow) < 0
    ):
        raise ValueError("invalid fabric")
    count, m, n, _ = g.shape
    w = np.broadcast_to(np.asarray(pins, float), (m, n)).reshape(-1, 1)
    if not np.isfinite(w).all() or (w < 0).any() or (w > 1).any():
        raise ValueError("pin weights")
    c = np.zeros((count, 0, 7)) if capsules is None else np.asarray(capsules, float)
    if (
        c.ndim != 3
        or c.shape[0] != count
        or c.shape[-1] != 7
        or not np.isfinite(c).all()
        or (c[:, :, 6] < 0).any()
    ):
        raise ValueError("capsules")
    g = g.reshape(count, -1, 3)
    ids = np.arange(m * n).reshape(m, n)
    links = []
    for di, dj, strength in [
        (1, 0, 1),
        (0, 1, 1),
        (1, 1, 0.55),
        (1, -1, 0.55),
        (2, 0, 0.24),
        (0, 2, 0.24),
    ]:
        a = ids[: m - di]
        b = np.roll(ids[di:], -dj, axis=1)
        if not wrap:
            sl = slice(max(0, -dj), min(n, n - dj))
            a, b = a[:, sl], b[:, sl]
        if a.size:
            links.append(
                np.column_stack((a.ravel(), b.ravel(), np.full(a.size, strength)))
            )
    i, j, k = np.vstack(links).T
    i, j = i.astype(int), j.astype(int)
    rest = np.linalg.norm(g[0, i] - g[0, j], axis=1)
    free = 1 - w
    scale = k / np.maximum(1e-9, (free[i] + free[j]).ravel())
    val = np.bincount(np.r_[i, j], np.r_[k, k], minlength=m * n)[:, None]
    dt = 1 / (fps * steps)
    result = g.copy()
    p = g[0].copy()

    def project(t, p):
        if contact is None:
            return p
        q = np.asarray(contact(t, p.copy()), float)
        if q.shape != p.shape or not np.isfinite(q).all():
            raise ValueError("invalid contact projection")
        if np.any((w[:, 0] == 1) & (np.linalg.norm(q - p, axis=1) > 1e-6)):
            raise ValueError("anchor intersects collider")
        return q

    def continuous(t0, t1, old, p):
        if swept_contact is None:
            return p
        q = np.asarray(swept_contact(t0, t1, old.copy(), p.copy()), float)
        if q.shape != p.shape or not np.isfinite(q).all():
            raise ValueError("Invalid swept contact")
        if np.any((w[:, 0] == 1) & (np.linalg.norm(q - p, axis=1) > 1e-6)):
            raise ValueError("Pinned vertex crossed the moving support")
        return q

    p = project(0, p)
    p = continuous(0, 0, p, p)
    result[0] = p
    vel = np.zeros_like(p)
    for frame in range(1, count):
        for sub in range(steps):
            u = (sub + 1) / steps
            goal = g[frame - 1] * (1 - u) + g[frame] * u
            old = p
            p = (
                p
                + vel * (dt * np.exp(-drag * dt))
                + dt * dt * (np.array(gravity) + follow * (goal - p))
            )
            p += w * (goal - p)
            colliders = c[frame - 1] * (1 - u) + c[frame] * u
            for it in range(iterations):
                v = p[j] - p[i]
                dv = (
                    v
                    * (
                        scale
                        * (1 - rest / np.maximum(1e-10, np.linalg.norm(v, axis=1)))
                    )[:, None]
                )
                corr = np.stack(
                    [
                        np.bincount(i, dv[:, k], minlength=m * n)
                        - np.bincount(j, dv[:, k], minlength=m * n)
                        for k in range(3)
                    ],
                    axis=1,
                )
                p += 1.52 * free * corr / np.maximum(val, 1)
                for seg in colliders:
                    a, b = seg[:3], seg[3:6]
                    axis = b - a
                    diff = p - a
                    diff -= (
                        np.clip(diff @ axis / max(1e-15, axis @ axis), 0, 1)[:, None]
                        * axis
                    )
                    radius = np.linalg.norm(diff, axis=1)
                    p += (
                        diff
                        * np.maximum(0, seg[6] / np.maximum(radius, 1e-10) - 1)[:, None]
                    )
                p[:, 2] = np.maximum(floor, p[:, 2])
                p += w * (goal - p)
            p = project(frame - 1 + u, p)
            p = continuous(frame - 1 + sub / steps, frame - 1 + u, old, p)
            vel = (p - old) / dt
        result[frame] = p
    if not np.isfinite(result).all():
        raise ArithmeticError("unstable cloth")
    return result.reshape(count, m, n, 3)


def capture(obj, frames, first=1):
    """Bake sampled local vertices as Blender keys, retaining materials and UVs."""
    p = np.asarray(frames, float).reshape(len(frames), -1, 3)
    if (
        len(obj.data.vertices) != p.shape[1]
        or not np.isfinite(p).all()
        or obj.data.shape_keys
    ):
        raise ValueError("invalid capture")
    from .blender_motion import _vertex_keys

    samples = np.ascontiguousarray(p, "f").reshape(len(p), -1)
    _vertex_keys(obj, range(first, first + len(p)), samples, label="Frame {}")


def mesh_contact(vertices, triangles, directions, *, gap, reach):
    """Build a subframe projection callback from T x V x 3 collider samples.
    Directions: constant vector, cloth vertex normals or callable(time,points).
    Use only on the appropriate side of a surface with known ray reach.
    """
    from .tailoring import contact_project
    from mathutils.bvhtree import BVHTree

    p = np.asarray(vertices, float)
    f = np.asarray(triangles)
    if (
        p.ndim != 3
        or p.shape[2] != 3
        or not len(p)
        or not np.isfinite(p).all()
        or f.ndim != 2
        or f.shape[1] != 3
        or f.dtype.kind not in "iu"
        or not len(f)
        or f.min() < 0
        or f.max() >= p.shape[1]
        or not 0 < gap < reach
    ):
        raise ValueError("invalid sampled surface")
    faces = f.tolist()

    def apply(t, points):
        if t < 0 or t > len(p) - 1:
            raise ValueError("missing collider frame")
        i = int(t)
        v = p[i] + (t - i) * (p[min(i + 1, len(p) - 1)] - p[i])
        tree = BVHTree.FromPolygons(v.tolist(), faces, all_triangles=True)
        d = directions(t, points) if callable(directions) else directions
        return contact_project(points, d, tree, gap, reach)

    return apply
