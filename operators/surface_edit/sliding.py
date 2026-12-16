"""Target-to-mesh sliding contours for calibrated local triangle patches."""

import numpy as np
from .projection import project_camera


class NoVisibleEdge(ValueError):
    pass


def _cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def sliding_edges(points, faces, camera, targets, *, candidates=None, boundary=True):
    """Return residual, edge vertex IDs and two endpoint Jacobians per target.
    Orthographic row 0 cross row 1 points away from the camera.
    All faces occlude, even when endpoint candidates restrict correspondence.
    """
    p = np.asarray(points, float)
    f = np.asarray(faces)
    m = np.asarray(camera, float)
    goal = np.asarray(targets, float)
    if (
        goal.ndim != 2
        or goal.shape[1] != 2
        or not len(goal)
        or not np.isfinite(goal).all()
    ):
        raise ValueError("expected finite Nx2 target pixels")
    uv, jac = project_camera(p, m)
    if np.linalg.norm(m[2, :3]) > 0:
        depth = -1 / (p @ m[2, :3] + m[2, 3])
    else:
        axis = np.cross(m[0, :3], m[1, :3])
        if not np.linalg.norm(axis):
            raise ValueError("degenerate camera")
        depth = p @ (axis / np.linalg.norm(axis))
    tri = uv[f]
    a = tri[:, 0]
    u = tri[:, 1] - a
    v = tri[:, 2] - a
    area = _cross(u, v)
    sign = np.where(abs(area) > 1e-10, np.sign(area), 0)
    pairs = np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    edges, inv, count = np.unique(
        pairs, axis=0, return_inverse=True, return_counts=True
    )
    sums = np.bincount(inv.ravel(), weights=np.repeat(sign, 3))
    keep = ((count == 2) & (abs(sums) < 2)) | ((count == 1) & boundary)
    keep &= np.bincount(inv.ravel(), weights=np.repeat(abs(sign), 3)) > 0
    if candidates is not None:
        keep &= np.isin(edges, candidates).all(1)
    edges = edges[keep]
    vec = uv[edges[:, 1]] - uv[edges[:, 0]]
    lengths = (vec * vec).sum(1)
    edges = edges[lengths > 1e-12]
    vec = vec[lengths > 1e-12]
    lengths = lengths[lengths > 1e-12]
    lo = tri.min(1) - 1e-7
    hi = tri.max(1) + 1e-7
    eps = max(1.0, np.ptp(depth)) * 1e-7

    def hidden(q, z):
        ix = np.flatnonzero((sign != 0) & (lo <= q).all(1) & (hi >= q).all(1))
        r = q - a[ix]
        x = _cross(r, v[ix]) / area[ix]
        y = _cross(u[ix], r) / area[ix]
        inside = (x >= -1e-8) & (y >= -1e-8) & (x + y <= 1 + 1e-8)
        zz = depth[f[ix]]
        front = zz[:, 0] * (1 - x - y) + x * zz[:, 1] + y * zz[:, 2]
        return np.any(inside & (front < z - eps))

    result = []
    for target in goal:
        t = np.clip(((target - uv[edges[:, 0]]) * vec).sum(1) / lengths, 0, 1)
        q = uv[edges[:, 0]] + vec * t[:, None]
        for k in np.argsort(((q - target) ** 2).sum(1)):
            i, j = edges[k]
            w = t[k]
            if hidden(q[k], (1 - w) * depth[i] + w * depth[j]):
                continue
            residual = q[k] - target
            left, right = (1 - w) * np.eye(2), w * np.eye(2)
            if 0 < w < 1:
                # Differentiate both the foot of the perpendicular and
                # the rotation of the line. Endpoint hits stay clamped.
                tangent = np.outer(vec[k], vec[k]) / lengths[k]
                rotation = np.outer(vec[k], residual) / lengths[k]
                left += rotation - (1 - w) * tangent
                right -= rotation + w * tangent
            result.append(
                (
                    residual,
                    edges[k],
                    left @ jac[i],
                    right @ jac[j],
                )
            )
            break
        else:
            raise NoVisibleEdge("no visible contour in candidate region")
    return tuple(map(np.asarray, zip(*result)))
