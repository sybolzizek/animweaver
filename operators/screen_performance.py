"""Compose existing takes using 2D observations. All joints remain in object space."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from .impact_lens import _axes, _path, _smooth
from .partner_motion import unit
from .body_tasks import act


def fit_view(
    tracks,
    shot,
    frame,
    marks,
    *,
    vectors=(),
    view=None,
    focal=(20.0, 100.0),
    aspect=16 / 9,
    sensor=24.0,
):
    """Refine one perspective key without moving the cast.

    marks maps a track to (screen x, y, confidence). vectors are
    (start, end, dx, dy, confidence), in fractions of the gate, y down.
    Optional view is a unit direction from subject to lens and its weight.
    Unlike the principal ray this accounts for off-centre framing.
    Returns an impact_lens key, ready for interpolation within this shot.
    """
    from scipy.optimize import least_squares

    i = np.searchsorted(tracks["time"], frame)
    if i >= len(tracks["time"]) or tracks["time"][i] != frame:
        raise ValueError("Use an exposed frame")
    if not (0 < focal[0] < focal[1] and aspect > 0 and sensor > 0) or len(marks) < 4:
        raise ValueError("Need a positive camera gate and four or more landmarks")
    names = list(dict.fromkeys([*marks, *(k for row in vectors for k in row[:2])]))
    xyz = np.array([tracks[k][i] - tracks[shot.subject][i] for k in names])
    if xyz.shape != (len(names), 3) or not np.isfinite(xyz).all():
        raise ValueError("Expected finite three-dimensional marks")
    goal = np.array([*marks.values(), *(r[2:] for r in vectors)], float)
    if not np.isfinite(goal).all() or np.any(goal[:, 2] <= 0):
        raise ValueError("Marks need positive confidence")
    edge = np.array(
        [(names.index(a), names.index(b)) for a, b, *_ in vectors], int
    ).reshape(-1, 2)
    base = _path(shot.keys, [frame])[0]
    if view is not None:
        direction, strength = view
        direction = np.asarray(direction, float)
        if (
            direction.shape != (3,)
            or not np.isfinite(direction).all()
            or np.linalg.norm(direction) < 1e-7
            or not strength >= 0
        ):
            raise ValueError("Invalid viewing direction")
        direction = direction / np.linalg.norm(direction)

    def residual(key):
        a, e, r, h, mm, gx, gy = key
        b = _axes(a, e, r)
        d = h * mm / sensor
        offset = np.array([(0.5 - gx) * h * aspect, (gy - 0.5) * h, d])
        local = xyz @ b.T - offset
        depth = -local[:, 2:]
        uv = 0.5 + local[:, :2] * [1 / aspect, -1] * mm / sensor / np.maximum(
            0.025, depth
        )
        delta = (
            np.vstack((uv[: len(marks)], uv[edge[:, 1]] - uv[edge[:, 0]])) - goal[:, :2]
        )
        err = (delta * [aspect, 1] * np.sqrt(goal[:, 2:])).ravel()
        # Penalise marks behind the camera and retain the lens prior in
        # shallow shots, where focal length and distance trade off freely.
        reg = [(mm - base[4]) * 0.006, (a - base[0]) * 0.00045, (r - base[2]) * 0.0005]
        if view is not None:
            reg.extend(
                (b.T @ offset / np.linalg.norm(offset) - direction) * np.sqrt(strength)
            )
        return np.r_[err, reg, np.minimum(depth.ravel() - 0.04, 0) * 10]

    lo = [base[0] - 85, -83, base[2] - 80, base[3] * 0.4, focal[0], -0.3, -0.3]
    hi = [base[0] + 85, 83, base[2] + 80, base[3] * 2, focal[1], 1.3, 1.3]
    result = least_squares(
        residual, np.clip(base, lo, hi), bounds=(lo, hi), x_scale="jac"
    )
    if not result.success:
        raise RuntimeError(result.message)
    return (frame, *result.x.tolist())


def fit_insert(tracks, shot, readings, *, aspect=16 / 9, sensor=24.0):
    """Fit a calibrated insert to visible anatomical marks. No gradient through a cut.
    Keys describe the lens prior. Each reading maps a name to (u,v,importance).
    Off-centre perspective offsets are solved in gate space at each lens candidate.
    """
    frames = np.array([row[0] for row in shot.keys])
    ii = np.searchsorted(tracks["time"], frames)
    prior = _path(shot.keys, frames)
    az, el, rr, scale = np.meshgrid(
        np.arange(-24, 25, 3),
        np.arange(-15, 16, 3),
        np.arange(-12, 13, 4),
        np.linspace(0.8, 1.18, 6),
        indexing="ij",
    )
    az, el, rr, scale = (z.flatten() for z in (az, el, rr, scale))
    penalty = (
        (az / 210) ** 2 + (el / 116) ** 2 + (rr / 110) ** 2 + ((scale - 1) * 0.45) ** 2
    )
    found = []
    for i, initial, obs in zip(ii, prior, readings, strict=True):
        a, e, r, h, mm, gx, gy = initial
        b = _axes(a + az, e + el, r + rr)
        center = tracks[shot.subject][i]
        xyz = np.array([tracks[k][i] - center for k in obs])
        uvw = np.array(list(obs.values()))
        d = mm * h * scale / sensor
        loc = b @ xyz.T
        mag = d[:, None] / np.maximum(0.035, d[:, None] - loc[:, 2])
        base = (
            loc[:, :2].transpose(0, 2, 1)
            * [1 / aspect, -1]
            / (h * scale[:, None, None])
        )
        w = uvw[:, 2]
        bias = base * mag[:, :, None] + 0.5 - uvw[:, :2]
        shift = -(bias * (w * mag)[:, :, None]).sum(1) / ((mag**2) @ w)[:, None]
        diff = bias + mag[:, :, None] * shift[:, None, :]
        score = penalty + np.sum((diff * [aspect, 1]) ** 2, 2) @ w
        for k in shot.readable:
            face = -tracks[k + ":matrix"][i, :, 1]
            score += (
                np.maximum(
                    0.0,
                    (0.69 if k == shot.subject.split(":")[0] else 0.14)
                    - b[:, 2] @ face,
                )
                ** 2
            )
        m = score.argmin()
        found.append(
            [a + az[m], e + el[m], r + rr[m], h * scale[m], mm, *(0.5 + shift[m])]
        )
    return replace(
        shot,
        keys=tuple(
            (float(f), *row.tolist())
            for f, row in zip(frames, _smooth(np.array(found), 0.46))
        ),
        counter=(),
        readable=(),
    )


def rays(rows, points, aspect=16 / 9, sensor=24.0):
    """Rays through normalized screen positions in vertical-sensor camera rows."""
    c = np.asarray(rows, float)
    origin = c[:, 1:4]
    normal = unit(origin - c[:, 4:7])
    b = _axes(
        np.rad2deg(np.arctan2(normal[:, 0], -normal[:, 1])),
        np.rad2deg(np.arcsin(normal[:, 2])),
        np.rad2deg(c[:, 8]),
    )
    offset = (np.asarray(points) - 0.5) * [aspect, -1] * sensor / c[:, 7, None]
    return origin, unit(np.einsum("nij,ni->nj", b[:, :2], offset) - normal)


def lead_hand(tracks, rest, rows, readings, *, actor="A", side="L"):
    """Turn the lead arm onto the nearest intersection of the image ray and the
    shoulder's reach sphere. Keep the elbow, wrist roll and finger contact pose.
    For rays that miss, use the tangent closest to the observation. Never stretch.
    """
    from scipy.spatial.transform import Rotation

    t = tracks["time"]
    ix = np.flatnonzero((t >= readings[0][0]) & (t <= readings[-1][0]))
    targets = _path(readings, t[ix])
    eye, direction = rays(np.asarray(rows)[ix], targets[:, :2])
    suffix = "." + side

    def v(n):
        return tracks[actor + ":" + n + suffix][ix]

    shoulder = v("shoulder")
    u = v("hand") - shoulder
    radius = np.linalg.norm(u, axis=1)
    leg = shoulder - eye
    distance = (leg * direction).sum(1)
    perp = leg - distance[:, None] * direction
    root = radius**2 - (perp * perp).sum(1)
    a = np.sqrt(np.maximum(0.0, root))
    dst = direction * (distance - a)[:, None] - leg
    missed = root < 0
    if missed.any():
        v0 = unit(leg)
        tangent = unit(direction - v0 * (v0 * direction).sum(1, keepdims=True))
        ratio = (radius / np.maximum(1e-6, np.linalg.norm(leg, axis=1)))[:, None]
        dst[missed] = (-ratio * v0 + tangent * np.sqrt(np.maximum(0, 1 - ratio**2)))[
            missed
        ]
    u, w = unit(u), unit(dst)
    swing = np.column_stack((np.cross(u, w), 1 + (u * w).sum(1)))
    opposite = np.linalg.norm(swing, axis=1) < 1e-8
    if np.any(opposite):
        old_axis = u[opposite]
        other = np.eye(3)[np.argmin(np.abs(old_axis), axis=1)]
        swing[opposite, :3] = unit(np.cross(old_axis, other))
        swing[opposite, 3] = 0.0
    q = Rotation.from_quat(swing)
    turn = Rotation.from_rotvec(q.as_rotvec() * targets[:, 2, None]).as_matrix()
    key = "upperarm01" + suffix
    parent = rest["bones"][key][0]
    rot = np.broadcast_to(np.eye(3), (len(ix), 3, 3))
    while parent:
        if actor + "_" + parent in tracks:
            rot = (
                Rotation.from_quat(
                    tracks[actor + "_" + parent][ix][:, [1, 2, 3, 0]]
                ).as_matrix()
                @ rot
            )
        parent = rest["bones"][parent][0]
    arr = tracks[actor + "_" + key]
    old = Rotation.from_quat(arr[ix][:, [1, 2, 3, 0]]).as_matrix()
    result = Rotation.from_matrix(rot.transpose(0, 2, 1) @ turn @ rot @ old).as_quat()[
        :, [3, 0, 1, 2]
    ]
    arr[ix] = result * np.where((result * arr[ix]).sum(1, keepdims=True) < 0, -1.0, 1.0)
    for mark in ("elbow", "wrist", "hand", "grip", "tips"):
        var = actor + ":" + mark + suffix
        if var in tracks:
            tracks[var][ix] = shoulder + act(turn, tracks[var][ix] - shoulder)
    return np.linalg.norm(np.cross(v("hand") - eye, direction), axis=-1)
