"""Audit evaluated eye visibility against the projected lower margin, before shading."""

import numpy as np


def ownership(vertices, triangles, eye_faces, camera, size, raster):
    """Binary depth test for a head with two material classes, positive Z toward viewer."""
    p = np.asarray(vertices, float)
    f = np.asarray(triangles)
    mask = np.asarray(eye_faces, bool)
    m = np.asarray(camera, float)
    if m.shape != (2, 4) or mask.shape != (len(f),) or not mask.any() or mask.all():
        raise ValueError("expected a camera and both eye and skin triangles")
    axis = np.cross(m[1, :3], m[0, :3])
    if np.linalg.norm(axis) < 1e-10:
        raise ValueError("degenerate camera")
    uv = p @ m[:, :3].T + m[:, 3]
    z = p @ (axis / np.linalg.norm(axis))

    def layer(indices):
        return raster(uv[indices], *size, z[indices])

    return layer(f[mask]) > layer(f[~mask])


def below_margin(visible, curve, allowance=1.0):
    """Report visible globe pixels below a single ordered x-monotone lid polyline."""
    points = np.asarray(curve, float)
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or len(points) < 2
        or not np.isfinite(points).all()
    ):
        raise ValueError("expected projected lid points")
    if points[-1, 0] < points[0, 0]:
        points = points[::-1]
    if (np.diff(points[:, 0]) <= 0).any():
        raise ValueError("margin doubles back")
    y, x = np.where(visible)
    d = y - np.interp(x, *points.T, left=np.inf, right=np.inf)
    return dict(pixels=int((d > allowance).sum()), max_px=float(d.max(initial=0)))
