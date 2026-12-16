"""Apply solved optics to Blender control vertices using only NumPy."""

import numpy as np


def warp_optics(points, center, axis, radius, controls):
    c = np.asarray(controls, float)
    center = np.asarray(center, float)
    axis = np.asarray(axis, float)
    if (
        c.shape != (7,)
        or axis.shape != (3,)
        or center.shape != (3,)
        or not np.isfinite(np.r_[c, center, axis, radius]).all()
        or not np.isclose(np.linalg.norm(axis), 1.0)
        or radius <= 0
        or c[5] <= -1
        or abs(c[6]) > 0.25
    ):
        raise ValueError("invalid optical transform")
    a = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    a /= np.linalg.norm(a)
    axes = np.stack([a, np.cross(axis, a)])
    v = np.asarray(points, float) - center
    z = v @ axis
    tangent = v - z[..., None] * axis
    # Taper across the limbus, keeping the posterior cap fixed. Preserve
    # distance to the center on the curved anterior surface.
    w = np.clip((z / radius - 0.32) / 0.42, 0, 1)
    out = v + tangent * (c[6] * w * w * (3 - 2 * w))[..., None]
    out *= (
        np.linalg.norm(v, axis=-1) / np.maximum(np.linalg.norm(out, axis=-1), 1e-14)
    )[..., None]
    x, y, z = c[3:5] @ axes
    theta = np.linalg.norm([x, y, z])
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    R = (
        np.eye(3)
        + np.sinc(theta / np.pi) * K
        + 0.5 * np.sinc(theta / (2 * np.pi)) ** 2 * (K @ K)
    )
    return center + c[:3] + (1 + c[5]) * (out @ R.T)
