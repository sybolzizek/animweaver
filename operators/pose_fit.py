"""Rest-space pose controls, motion envelope and local volume correctives."""

import numpy as np


def pose_delta(rig, name, rotation, frame=None):
    """Apply a rest-axis rotation after ancestors. Omit frame for a static fit."""
    pb = rig.pose.bones[name]
    basis = pb.bone.matrix_local.to_quaternion()
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = basis.inverted() @ rotation @ basis
    if frame is not None:
        pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)


def bulge(
    p, start, end, *, center=0.5, width=0.25, radius=0.08, amount=0.006, side=None
):
    """Radial pose-space offset inside a finite bone segment, optionally biased to a side."""
    a = np.asarray(start, float)
    axis = np.asarray(end, float) - a
    if axis @ axis <= 0 or width <= 0 or radius <= 0:
        raise ValueError("invalid segment")
    q = np.asarray(p, float) - a
    t = q @ axis / (axis @ axis)
    r = q - t[:, None] * axis
    dist = np.linalg.norm(r, axis=1)
    normal = r / np.maximum(dist[:, None], 1e-10)
    w = np.exp(-(((t - center) / width) ** 2)) * np.sin(np.pi * np.clip(t, 0, 1)) ** 2
    w *= np.clip((radius - dist) / (0.25 * radius), 0, 1)
    if side is not None:
        n = np.asarray(side, float)
        if not np.linalg.norm(n):
            raise ValueError("invalid side")
        w *= np.clip(normal @ (n / np.linalg.norm(n)), 0, 1) ** 2
    return normal * (amount * w)[:, None]


def radial_envelope(samples, levels, angles, *, dz, da, minimum, clearance):
    """Upper envelope of XYZ point samples in a moving cylindrical frame, periodic angular bins."""
    if dz <= 0 or da <= 0 or clearance < 0:
        raise ValueError("invalid neighborhood")
    x, y, z = np.vstack(samples).T
    if not np.isfinite([x, y, z]).all():
        raise ValueError("invalid samples")
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    out = np.broadcast_to(np.asarray(minimum, float), (len(levels), len(angles))).copy()
    for k, h in enumerate(levels):
        ids = np.flatnonzero(abs(z - h) <= dz)
        for j, a in enumerate(angles):
            ind = ids[abs((theta[ids] - a + np.pi) % (2 * np.pi) - np.pi) <= da]
            if len(ind):
                out[k, j] = max(out[k, j], np.max(r[ind]))
    return out + clearance


def clearance_band(radii, minimum, maximum):
    """Bounds for a fixed shell given corresponding body radii across poses.
    Positive excess means rigid fitting cannot meet both limits on that ray.
    Missing ray samples must be resolved by the caller before fitting.
    """
    a = np.asarray(radii, float)
    if (
        a.ndim < 2
        or not a.size
        or not np.isfinite(a).all()
        or (a < 0).any()
        or not 0 <= minimum <= maximum
        or not np.isfinite(maximum)
    ):
        raise ValueError("expected finite pose by ray data and ordered clearances")
    lower = a.max(axis=0) + minimum
    upper = a.min(axis=0) + maximum
    return lower, upper, np.maximum(0, lower - upper)
