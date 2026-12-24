"""Phase paths and receding horizon tracking for articulated point masses."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, RotationSpline
from .stance import _dynamics


def sample_path(times, points, query, *, orientations=None, pace=1, attack=1):
    """World/local splines. Optional xyzw quaternion controls use shortest rotations."""
    if (
        not np.isfinite([pace, attack]).all()
        or pace <= 0
        or not np.isfinite(query).all()
    ):
        raise ValueError("Invalid timing")
    t = np.asarray(times, float) / pace
    x = np.asarray(points, float)
    if (
        t.ndim != 1
        or x.ndim < 1
        or not np.isfinite(t).all()
        or len(t) < 2
        or x.shape[0] != len(t)
        or min(attack, pace) <= 0
        or not np.all(np.diff(t) > 0)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid path")
    u = np.clip(np.asarray(query, float), t[0], t[-1])
    i = np.clip(np.searchsorted(t, u) - 1, 0, len(t) - 2)
    v = (u - t[i]) / (t[i + 1] - t[i])
    # C1 easing preserves event boundaries.
    if not 0.5 <= attack <= 2:
        raise ValueError("attack outside [.5,2]")
    u = t[i] + (t[i + 1] - t[i]) * (v + (attack - 1) * v * (1 - v) * (2 * v - 1))
    path = PchipInterpolator(t, x, axis=0)(u)
    if orientations is None:
        return path
    return path, RotationSpline(t, Rotation.from_quat(orientations))(u).as_matrix()


def predict(reference, model, masses, support, scales, *, fps=24, horizon=14, brake=1):
    """Receding horizon linearized inverse dynamics. model(q) -> frames x masses x xyz.
    Soft ground wrench tracking; no friction or torque feasibility guarantee.
    """
    from scipy.linalg import solve

    ref = np.asarray(reference, float)
    n, d = ref.shape
    w = np.asarray(masses, float)
    scale = np.asarray(scales, float)
    base = np.asarray(support, float)
    if (
        not isinstance(horizon, (int, np.integer))
        or horizon < 2
        or not np.isfinite([fps, brake]).all()
        or not np.isfinite(base).all()
        or not np.isfinite(scale).all()
        or n < 3
        or base.shape != (n, 2)
        or scale.shape != (d,)
        or min(scale) <= 0
        or brake <= 0
        or not np.isfinite(ref).all()
    ):
        raise ValueError("invalid tracker")
    p = model(ref)
    _, loads, forces, _ = _dynamics(p, w, fps, allow_flight=True)
    J = (
        np.stack([(model(ref + delta) - p) * 1e5 for delta in np.eye(d) * 1e-5], -1)
        * scale
    )
    # Linearize ground moment around the moving support target.
    r = p - np.column_stack([base, np.zeros(n)])[:, None, :]
    mg = w.sum() * 9.81
    moment = np.cross(r, loads).sum(1)

    def wrench(f, m):
        return (
            np.concatenate([f, m], axis=1)
            / mg
            * np.array([0.65, 0.65, 3.5, 16, 16, 3])[None, :, None]
        )

    W = wrench((forces - [0, 0, mg])[:, :, None], moment[:, :, None])[:, :, 0]
    A = (
        wrench(
            (J * w[None, :, None, None]).sum(1),
            np.cross(r[:, :, :, None], J * w[None, :, None, None], axis=2).sum(1),
        )
        * fps**2
    )
    B = wrench(
        np.zeros_like(A[:, :3]), np.cross(J, loads[:, :, :, None], axis=2).sum(1)
    )

    # The next state closes the acceleration stencil at the preceding sample.
    def effects(jac):
        return (
            wrench(
                (jac * w[None, :, None, None]).sum(1),
                np.cross(r[:, :, :, None], jac * w[None, :, None, None], axis=2).sum(1),
            )
            * fps**2
        )

    blocks = np.concatenate(
        [
            effects(J[np.maximum(0, np.arange(n) - 1)]),
            B - 2 * A,
            effects(J[np.minimum(n - 1, np.arange(n) + 1)]),
        ],
        axis=2,
    )
    prev = np.maximum(0, np.arange(n) - 1)
    blocks, W = blocks[prev], W[prev]
    # Variables are normalized posture corrections. Every row couples three frames.
    Q = np.broadcast_to(np.eye(d) * 0.52, (n, d, d)).copy()
    D = np.kron(np.array([[1.0, -2.0, 1.0]]), np.eye(d)) * brake * 2.5
    L = blocks.transpose(0, 2, 1) @ blocks + D.T @ D
    g = (blocks.transpose(0, 2, 1) @ W[:, :, None])[..., 0]
    x = np.zeros((n + 2, d))
    # Terminal divergent component of motion. A velocity penalty alone lets the
    # preview drive the COM away from a moving support to get the right instant COP.
    com = np.average(p, axis=1, weights=w)
    jac = np.average(J, axis=1, weights=w)
    for i in range(n):
        h = min(horizon, n - i)
        H = np.zeros(((h + 2) * d, (h + 2) * d))
        b = np.zeros(len(H))
        for j in range(h):
            sl = slice(j * d, (j + 3) * d)
            H[sl, sl] += L[i + j]
            b[sl] += g[i + j]
            k = (j + 2) * d
            H[k : k + d, k : k + d] += Q[i + j]
        # Fix the last two executed states. Penalize residual velocity at the horizon.
        H[-2 * d :, -2 * d :] += (
            np.kron([[1.0, -1.0], [-1.0, 1.0]], np.eye(d)) * 12 * brake
        )
        k = i + h - 1
        decay = fps * np.sqrt(max(0.05, com[k, 2]) / 9.81)
        capture = np.column_stack([-decay * jac[k - 1, :2], (1 + decay) * jac[k, :2]])
        error = com[k, :2] - base[k] + decay * (com[k, :2] - com[k - 1, :2])
        H[-2 * d :, -2 * d :] += 1800 * (capture.T @ capture)
        b[-2 * d :] += 1800 * (capture.T @ error)
        a = 2 * d
        y = solve(H[a:, a:], -b[a:] - H[a:, :a] @ x[i : i + 2].ravel(), assume_a="pos")
        x[i + 2] = np.clip(y[:d], -2, 2)
    from scipy.ndimage import gaussian_filter1d

    return gaussian_filter1d(ref + x[2:] * scale, 1.35, axis=0, mode="nearest")
