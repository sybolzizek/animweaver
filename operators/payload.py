"""Captured task features and compliant vertical loading for level, equal-height stations."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from .mocap import read_bvh


def capture_channels(seat, box, t):
    """CMU 143_18 first sit/stand and 143_11 two-hand pickup/deposit, sampled at 24 Hz."""
    a, b = [read_bvh(path, 24)[0] for path in (seat, box)]

    def pitch(p):
        v = p["Neck"] - p["Hips"]
        return np.arctan2(np.linalg.norm(v[:, :2], axis=1), v[:, 2])

    def sample(y, marks, frames):
        return PchipInterpolator(np.arange(len(y)), gaussian_filter1d(y, 1.4))(
            PchipInterpolator(marks, frames)(np.clip(t, marks[0], marks[-1]))
        )

    def unit(v):
        return np.clip((v - v.min()) / max(np.ptp(v), 1e-8), 0, 1)

    def sit(v):
        return sample(v, [0, 1.45, 2, 2.94], [4, 39, 51, 76])

    def carry(v):
        return sample(
            v,
            [2.94, 4.03, 4.26, 5.22, 6.9, 7.85, 8.08, 9],
            [38, 52, 54, 68, 90, 102, 105, 120],
        )

    bend = unit(carry(pitch(b)))
    hands = carry((b["LeftHand"][:, 2] + b["RightHand"][:, 2]) * 0.5)
    elevation = np.interp(t, [0, 4.26, 5.22, 6.9, 7.85, 9], [0, 0, 1, 1, 0, 0])
    for lo, hi in [(4.26, 5.22), (6.9, 7.85)]:
        i = (t >= lo) & (t <= hi)
        elevation[i] = unit(hands[i])
    return dict(
        sit=unit(-sit(a["Hips"][:, 2])),
        lean=unit(sit(pitch(a))),
        bend=bend,
        load=gaussian_filter1d(elevation, 1.35),
    )


def mass_from_shell(p, faces, density=1000.0):
    # Integrate oriented triangles about a nearby origin.
    v = p - p.mean(0)
    q = np.asarray(faces)
    tri = np.concatenate([q[:, [0, i, i + 1]] for i in range(1, q.shape[1] - 1)])
    a, b, c = v[tri].transpose(1, 0, 2)
    return abs(np.einsum("ij,ij->", a, np.cross(b, c))) * density / 6


def supported_load(desired, mass, fps, grip, *, stiffness=3900.0, substeps=12):
    """Implicit damped hand spring against gravity. Horizontal motion is constrained."""
    desired = np.asarray(desired, float)
    if (
        mass < 0
        or fps <= 0
        or substeps < 1
        or stiffness <= 0
        or not np.isfinite(desired).all()
    ):
        raise ValueError("Invalid load")
    if mass == 0:
        return desired.copy(), np.zeros_like(desired)
    base = desired[0, 2]
    pos = desired.copy()
    dt = 1 / (fps * substeps)
    z = base
    v = 0.0
    c = 1.8 * np.sqrt(stiffness * mass)
    vertical = np.zeros(len(pos))
    for i in range(1, len(pos)):
        for j in range(substeps):
            alpha = (j + 1) / substeps
            g = grip[i - 1] * (1 - alpha) + grip[i] * alpha
            target = desired[i - 1, 2] * (1 - alpha) + desired[i, 2] * alpha
            k = stiffness * g
            v = (mass * v + dt * (k * (target - z) - mass * 9.81)) / (
                mass + dt * (c * g + dt * k)
            )
            z += v * dt
            if z < base:
                if (
                    np.linalg.norm(desired[i, :2] - desired[0, :2]) > 0.12
                    and np.linalg.norm(desired[i, :2] - desired[-1, :2]) > 0.12
                ):
                    raise ValueError("Unsupported load")
                z = base
                v = 0.0
            vertical[i] += max(0, k * (target - z) - c * g * v) / substeps
        pos[i, 2] = z
    force = mass * fps**2 * np.gradient(np.gradient(pos, axis=0), axis=0)
    force[:, 2] = vertical
    return pos, force
