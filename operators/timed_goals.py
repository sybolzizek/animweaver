"""Timed relations on named world-space tracks. Coordinates in metres, time in seconds."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Goal:
    point: str
    start: float
    stop: float
    value: object
    kind: str = "position"
    relative: str | None = None
    tolerance: float = 0.01
    weight: float = 1.0


def terms(tracks, t, goals):
    for g in goals:
        if not (
            0 <= g.start <= g.stop <= t[-1] + 1e-7 and min(g.tolerance, g.weight) > 0
        ):
            raise ValueError("invalid goal interval or scale")
        a = tracks[g.point] - (tracks[g.relative] if g.relative else 0.0)
        val = np.asarray(g.value, float)
        if not np.isfinite(val).all():
            raise ValueError("invalid goal")
        if g.kind == "velocity":
            a = np.gradient(a, t, axis=0)
        elif g.kind == "direction":
            if val.ndim == 0 or np.any(np.linalg.norm(val, axis=-1) < 1e-9):
                raise ValueError("zero direction")
            a = a / np.maximum(1e-8, np.linalg.norm(a, axis=1, keepdims=True))
            val = val / np.linalg.norm(val, axis=-1, keepdims=True)
        elif g.kind in ("distance", "clearance"):
            a = np.linalg.norm(a, axis=1, keepdims=True)
        elif g.kind != "position":
            raise ValueError(g.kind)
        if a.shape[1] == 1 and val.shape == (len(t),):
            val = val[:, None]
        if val.shape not in (a.shape, a.shape[1:]) and not (
            val.ndim == 0 and a.shape[1] == 1
        ):
            raise ValueError("target dimensions disagree with track")
        err = a - val
        if g.kind == "clearance":
            err = np.minimum(0, err)
        mask = (t >= g.start) & (t <= g.stop)
        if not mask.any():
            mask[np.argmin(abs(t - (g.start + g.stop) / 2))] = True
        yield g, err * mask[:, None]


def solve_tracks(seed, model, t, goals, scales, iterations=12):
    """model is frame-local FK. A velocity term couples adjacent frames."""
    from scipy.optimize import least_squares
    from scipy.sparse import diags, kron, csr_matrix, vstack

    n, d = seed.shape
    t = np.asarray(t, float)
    scales = np.asarray(scales, float)
    if (
        n < 3
        or t.shape != (n,)
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or scales.shape != (d,)
        or not np.isfinite(scales).all()
        or np.any(scales <= 0)
    ):
        raise ValueError("invalid timebase or control scales")
    if not goals:
        return seed.copy()

    def residual(z, pattern=False):
        z = z.reshape(seed.shape)
        data = model(seed + z * scales)
        out = []
        blocks = []
        for g, r in terms(data, t, goals):
            out.append((2.5 * r * g.weight / g.tolerance).ravel())
            if pattern:
                reach = 1 if g.kind == "velocity" else 0
                blocks.append(
                    kron(
                        diags(
                            [1.0] * (2 * reach + 1),
                            range(-reach, reach + 1),
                            shape=(n, n),
                        ),
                        np.ones((r.shape[1], d)),
                    )
                )
        if pattern:
            blocks.extend(
                [
                    diags(np.ones(n * d)),
                    kron(
                        diags([1.0, 1.0, 1.0], [0, 1, 2], shape=(n - 2, n)),
                        csr_matrix(np.eye(d)),
                    ),
                ]
            )
            return vstack(blocks, format="csr")
        return np.concatenate(out + [z.ravel(), 5 * np.diff(z, 2, axis=0).ravel()])

    x = np.zeros(seed.size)
    res = least_squares(
        residual,
        x,
        jac_sparsity=residual(x, True),
        max_nfev=iterations,
        bounds=(-2.0, 2.0),
    )
    return seed + res.x.reshape(seed.shape) * scales


def explain(tracks, t, goals):
    out = []
    for g, r in terms(tracks, t, goals):
        norm = np.linalg.norm(r, axis=1)
        k = int(norm.argmax()) if norm.max() else int(np.argmin(abs(t - g.start)))
        out.append(
            dict(
                point=g.point,
                relative=g.relative,
                kind=g.kind,
                time=float(t[k]),
                peak=float(norm[k]),
                tolerance=g.tolerance,
                met=bool(norm[k] <= g.tolerance),
                target_delta=r[k].tolist(),
                excess=max(0.0, float(norm[k] - g.tolerance)),
                frame=k + 1,
                interval=[g.start, g.stop],
            )
        )
    return out


def contacts(t, windows, fade=0.12):
    from .intent import ease

    if fade <= 0:
        raise ValueError("invalid contact fade")
    state = np.zeros((len(t), 2))
    for j, a, b in windows:
        if j not in (0, 1) or not 0 <= a < b <= t[-1] + 1e-6:
            raise ValueError("invalid contact")
        state[:, j] = np.maximum(
            state[:, j], ease(1 + (t - a) / fade) * ease(1 + (b - t) / fade)
        )
    if np.any(state.max(axis=1) < 0.99999):
        raise ValueError(
            "unsupported tool: overlap grip intervals or supply a flight solve"
        )
    return state


def wrap_tracks(times, bearings, windows, spacing=0.33):
    """Unwrap tangent shaft angles, taking the opposite route for the free hand.
    Supply stationary transfer knots at the opening and closing boundaries.
    """
    from scipy.interpolate import PchipInterpolator

    t = np.asarray(times, float)
    az = np.unwrap(np.asarray(bearings, float))
    hands = [az]
    offsets = []
    for j in range(2):
        fixed = np.zeros(len(t), bool)
        for side, a, b in windows:
            if side == j:
                fixed |= (t >= a - 1e-6) & (t <= b + 1e-6)
        ids = np.flatnonzero(fixed)
        if len(ids) < 2:
            raise ValueError("need two attached knots per hand")
        knots = az[ids].copy()
        for i in np.flatnonzero(np.diff(ids) > 1):
            jump = knots[i + 1] - knots[i]
            knots[i + 1 :] -= np.sign(jump) * 2 * np.pi
        h = PchipInterpolator(t[ids], knots)(np.clip(t, t[ids[0]], t[ids[-1]]))
        hands.append(h)
        offsets.append((0.5 - j) * spacing * np.cos(h))
    return np.column_stack(hands), np.column_stack(offsets)


@dataclass(frozen=True)
class RigidTrack:
    poses: object
    sockets: dict
    movable: bool = True


def coupled(seed, model, t, goals, scales, objects, iterations=12):
    """Add rigid XYZ + rotation-vector tracks to a frame-local articulated FK.
    A timed point equality is a contact; three non-collinear pairs lock a frame.
    """
    from scipy.spatial.transform import Rotation

    n, d = seed.shape
    blocks = [seed]
    widths = [np.asarray(scales, float)]
    cols = {}
    for name, obj in objects.items():
        pose = np.asarray(obj.poses, float)
        if pose.shape != (n, 6) or not np.isfinite(pose).all():
            raise ValueError("invalid rigid track")
        if obj.movable:
            cols[name] = slice(d, d + 6)
            d += 6
            blocks.append(pose)
            widths.append([0.1] * 3 + [0.3] * 3)

    def poses(q, name, obj):
        return q[:, cols[name]] if obj.movable else np.asarray(obj.poses)

    def forward(q):
        points = dict(model(q[:, : seed.shape[1]]))
        for name, obj in objects.items():
            pose = poses(q, name, obj)
            rot = Rotation.from_rotvec(pose[:, 3:])
            for key, offset in obj.sockets.items():
                label = name + "." + key
                if label in points:
                    raise ValueError("ambiguous socket " + label)
                points[label] = pose[:, :3] + rot.apply(offset)
        return points

    solved = solve_tracks(
        np.column_stack(blocks), forward, t, goals, np.concatenate(widths), iterations
    )
    return (
        solved[:, : seed.shape[1]],
        {name: poses(solved, name, obj) for name, obj in objects.items()},
        explain(forward(solved), t, goals),
    )


def motion_event(
    point,
    time,
    position,
    *,
    velocity=None,
    incoming=None,
    outgoing=None,
    relative=None,
    tolerance=0.035,
    speed_tolerance=0.45,
    fps=24,
):
    """Compile a point event. Transition velocities are sampled one frame either side."""
    goals = [Goal(point, time, time, position, relative=relative, tolerance=tolerance)]
    if fps <= 0 or not np.isfinite(fps):
        raise ValueError("invalid rate")
    for delta, vector in ((-1, incoming), (0, velocity), (1, outgoing)):
        if vector is not None:
            at = time + delta / fps
            goals.append(
                Goal(point, at, at, vector, "velocity", relative, speed_tolerance)
            )
    return goals
