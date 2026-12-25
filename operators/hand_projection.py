"""Fit a visible hand silhouette once and transport the gesture along a shot.

Camera coordinates are right/up/back. Mark positions are fractions of the
picture width and height with a top left origin. No mesh scaling is used.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import PchipInterpolator
from .hand_arc import _skeleton, _hand, _put, _marks
from .foreshorten import _world
from .body_tasks import act
from .impact_lens import _axes
from .partner_motion import unit
from .stance import basis, hinge


def _gate(rows):
    n = unit(rows[:, 1:4] - rows[:, 4:7])
    return _axes(
        np.degrees(np.arctan2(n[:, 0], -n[:, 1])),
        np.degrees(np.arcsin(n[:, 2])),
        np.degrees(rows[:, 8]),
    )


def _project(x, scale, aspect):
    return 0.5 + x[..., :2] * [1 / aspect, -1] * scale / np.maximum(0.02, -x[..., 2:])


def _digits(b, s):
    H, _ = _hand(b, s)
    wrist = b["wrist" + s][1]
    points = np.array(
        [
            [b[f"finger{d}-1" + s][1], *[b[f"finger{d}-{k}" + s][2] for k in (1, 2, 3)]]
            for d in range(1, 6)
        ]
    )
    return (points[:, 0] - wrist) @ H, np.linalg.norm(np.diff(points, axis=1), axis=-1)


def _directions(q, j):
    # MCP abduction is independent. PIP and DIP form a coupled arc.
    spread, base, mid = np.radians(q.reshape(4, 3).T)
    curl = base[:, None] + mid[:, None] * [0, 1, 1.62]
    return np.stack(
        [
            np.cos(curl) * np.cos(spread[:, None]),
            np.cos(curl) * np.sin(spread[:, None]),
            j * np.sin(curl),
        ],
        axis=-1,
    )


def _fit(b, s, scale, aspect, shoulder, wrist, knuckles, tips, dorsal):
    j = 1 if s == ".L" else -1
    root, length = _digits(b, s)
    arm = np.array([b[k + s][1] for k in ("upperarm01", "lowerarm01", "wrist")])
    span = np.linalg.norm(np.diff(arm, axis=0), axis=1).sum()

    def ray(point):
        return np.r_[(point - 0.5) * [aspect, -1] / scale, -1]

    line = ray(wrist)
    back = 1 if dorsal else -1
    radial = unit(ray(knuckles[0]) - ray(knuckles[-1]))
    initial = basis(unit(ray(knuckles[1]) - line) - unit(line) * 0.83, radial)
    if initial[:, 2] @ unit(line) * j * back < 0:
        raise ValueError("Knuckle order conflicts with the requested side of the palm")
    seed = np.array([[12, 8, 32], [2, 15, 34], [-4, 20, 38], [-11, 26, 44]]).ravel()
    prior = np.clip(-shoulder[2] - span * 0.86, 0.08, -shoulder[2])

    def decode(x):
        W = ray(x[:2]) * x[2]
        Q = Rot.from_rotvec(x[3:6]).as_matrix() @ initial
        bases = W + root[1:] @ Q.T
        joints = bases[:, None] + np.cumsum(
            (_directions(x[6:], j) @ Q.T) * length[1:, :, None], axis=1
        )
        return W, Q, bases, joints

    def cost(x):
        W, Q, anchors, chain = decode(x)
        dep = np.linalg.norm(W - shoulder) / span
        # A contact-free gesture still needs a plausible facing normal
        # and separation of the PIP, DIP and tip centres of adjacent digits.
        facing = j * back * Q[:, 2] @ unit(W)
        gaps = np.linalg.norm(np.diff(chain, axis=0), axis=2)
        delta = (
            _project(np.vstack((anchors, chain[:, -1])), scale, aspect)
            - np.vstack((knuckles, tips))
        ) * [aspect, 1]
        return np.r_[
            (x[:2] - wrist) * [1.7, 1],
            (delta[:4] * 1.15).ravel(),
            (delta[4:] * 1.5).ravel(),
            (x[6:] - seed) * 0.0013,
            (dep - 0.88) * 0.25,
            5 * max(0, dep - 0.965),
            0.32 * max(0, 0.49 - facing),
            0.06 * x[3:6],
            (x[2] - prior) * 0.18,
            12 * np.minimum(0, gaps - 0.018).ravel(),
        ]

    opt = least_squares(
        cost,
        np.r_[wrist, prior, np.zeros(3), seed],
        bounds=(
            np.r_[wrist - 0.09, 0.06, [-1.4] * 3, [-23, -6, 8] * 4],
            np.r_[wrist + 0.09, -shoulder[2] + span, [1.4] * 3, [25, 52, 76] * 4],
        ),
        x_scale="jac",
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    W, Q, anchors, chain = decode(opt.x)
    return (
        W,
        Q,
        _directions(opt.x[6:], j),
        _project(np.vstack((anchors, chain[:, -1])), scale, aspect),
    )


def match_hand(
    tracks,
    rest,
    rows,
    *,
    frame,
    knuckles,
    tips,
    trace,
    side="L",
    actor="A",
    dorsal=True,
    aspect=16 / 9,
    sensor=24.0,
):
    """Fit a visible free hand. The trace holds (time, wrist_u, wrist_v, influence).

    Supply camera rows on the full pose clock, and 4 MCP and 4 tip observations
    in index-to-pinky order at frame. A thumb hidden by the hand is tucked
    toward the palm. The other arm, clavicle, torso and camera stay unchanged.
    """
    t = np.asarray(tracks["time"])
    obs = np.asarray(trace, float)
    knuckles, tips = map(lambda x: np.asarray(x, float), (knuckles, tips))
    if (
        side not in ("L", "R")
        or len(rows) != len(t)
        or obs.ndim != 2
        or obs.shape[1] != 4
        or len(obs) < 2
        or not np.all(np.diff(obs[:, 0]) > 0)
        or not np.all(np.isfinite(obs))
        or min(obs[:, 3]) < 0
        or max(obs[:, 3]) > 1
        or knuckles.shape != (4, 2)
        or tips.shape != (4, 2)
        or min(aspect, sensor) <= 0
        or not np.isfinite([knuckles, tips]).all()
    ):
        raise ValueError("Invalid screen hand or wrist track")
    ix = np.flatnonzero((t >= obs[0, 0]) & (t <= obs[-1, 0]))
    if frame not in t[ix]:
        raise ValueError("Need an exposed key within trace")
    f = int(np.searchsorted(t[ix], frame))
    w = PchipInterpolator(obs[:, 0], obs[:, 1:])(t[ix])
    cam = np.asarray(rows, float)[ix]
    if (
        cam.shape != (len(ix), 9)
        or not np.isfinite(cam).all()
        or np.any(cam[:, 7] <= 0)
        or np.any(np.linalg.norm(cam[:, 1:4] - cam[:, 4:7], axis=1) < 1e-6)
    ):
        raise ValueError("Need one valid perspective camera per exposure")
    C = _gate(cam)
    b = _skeleton(rest)
    s = "." + side
    j = 1 if side == "L" else -1
    src = _world(tracks, actor, b, ix)
    shoulder = tracks[actor + ":shoulder" + s][ix]
    side_cam = act(C, shoulder - cam[:, 1:4])
    H, _ = _hand(b, s)
    W, Q, fingers, uv = _fit(
        b, s, cam[f, 7] / sensor, aspect, side_cam[f], w[f, :2], knuckles, tips, dorsal
    )
    # Reserve elbow flexion, and reconstruct a continuous wrist depth relative
    # to the moving shoulder. Preserve the residual of the anchor fit.
    gate = w[:, :2] + _project(W, cam[f, 7] / sensor, aspect) - w[f, :2]
    delta = side_cam[f, 2] - W[2]
    depth = -side_cam[:, 2] + delta
    ray = np.c_[(gate - 0.5) * [aspect, -1] * sensor / cam[:, 7:8], -np.ones(len(ix))]
    target = cam[:, 1:4] + act(C.transpose(0, 2, 1), ray * depth[:, None])
    arm = np.array([b[k + s][1] for k in ("upperarm01", "lowerarm01", "wrist")])
    wrist = C.transpose(0, 2, 1) @ Q @ H.T
    # Aim the elbow against the palm reach, with a downward/outboard bias.
    pole = unit(-act(wrist, H[:, 0]) + 0.45 * j * C[:, 0] - 0.6 * C[:, 1])
    mid, end, U, F = hinge(
        arm, shoulder, target, pole, rest_pole=[0, 1, 0], flex=(0.36, 2.45)
    )
    v = unit(end - mid)
    # At the gate edge the requested projection can run out of reach.
    # Release the fingertip target rather than kink the wrist to hold it.
    u = act(wrist, H[:, 0])
    bend = np.arccos(np.clip((u * v).sum(1), -1, 1))
    excess = np.maximum(0, bend - np.deg2rad(52))
    wrist = Rot.from_rotvec(unit(np.cross(u, v)) * excess[:, None]).as_matrix() @ wrist
    q = Rot.from_matrix(wrist @ F.transpose(0, 2, 1)).as_quat()
    angle = 2 * np.arctan2((q[:, :3] * v).sum(1), q[:, 3])
    angle = np.unwrap((angle + np.pi) % (2 * np.pi) - np.pi)
    angle -= np.round(angle[f] / (2 * np.pi)) * 2 * np.pi

    def roll(fraction):
        return Rot.from_rotvec(v * (angle * fraction)[:, None]).as_matrix() @ F

    parent = src["clavicle" + s]
    for key, goal in [
        ("upperarm01", U),
        ("lowerarm01", roll(0.21)),
        ("lowerarm02", roll(0.88)),
        ("wrist", wrist),
    ]:
        _put(
            tracks, actor + "_" + key + s, ix, parent.transpose(0, 2, 1) @ goal, w[:, 2]
        )
        parent = goal
    # Fold the thumb across the palm, away from the silhouette of the index.
    thumb = unit(
        np.array(
            [[0.62, 0.19, 0.76 * j], [0.68, -0.69, 0.25 * j], [0.45, -0.88, -0.13 * j]]
        )
    )
    for digit, directions in enumerate([thumb, *fingers], 1):
        prev = np.eye(3)
        for ph, aim in enumerate(directions, 1):
            key = f"finger{digit}-{ph}" + s
            rest_dir = unit(b[key][2] - b[key][1])
            if digit == 1:
                axis = np.cross(prev @ rest_dir, H @ aim)
                theta = np.arctan2(np.linalg.norm(axis), (prev @ rest_dir) @ (H @ aim))
                goal = Rot.from_rotvec(unit(axis) * theta).as_matrix() @ prev
            else:
                goal = basis(H @ aim, H[:, 1]) @ basis(rest_dir, H[:, 1]).T
            _put(
                tracks,
                actor + "_" + key,
                ix,
                np.broadcast_to(prev.T @ goal, (len(ix), 3, 3)),
                w[:, 2],
            )
            prev = goal
    prefix = actor + ":"
    old = tracks[prefix + "hand" + s][ix].copy()
    _marks(tracks, b, actor, s, ix)
    solved = _world(tracks, actor, b, ix)
    anchor = tracks[prefix + "hand" + s][ix]
    if prefix + "tips" + s in tracks:
        endmark = anchor.copy()
        for k in (1, 2, 3):
            name = f"finger3-{k}" + s
            endmark += act(solved[name], b[name][2] - b[name][1])
        tracks[prefix + "tips" + s][ix] = endmark
    if prefix + "grip" + s in tracks:
        delta = tracks[prefix + "grip" + s][ix] - old
        tracks[prefix + "grip" + s][ix] = anchor + act(
            solved["wrist" + s] @ src["wrist" + s].transpose(0, 2, 1), delta
        )
    v = unit(tracks[prefix + "wrist" + s][ix] - tracks[prefix + "elbow" + s][ix])
    return dict(
        projections=uv,
        reach_error=np.linalg.norm(end - target, axis=1),
        bend=np.degrees(
            np.arccos(np.clip((act(solved["wrist" + s], H[:, 0]) * v).sum(1), -1, 1))
        ),
    )


def _finger_bends(dirs, normal):
    """Use the posed curl plane, falling back to the palm for straight fingers."""
    axis = unit(np.cross(dirs[0], dirs[1]))
    axis = np.where((axis * normal).sum(1, keepdims=True) < 0.20, normal, axis)

    def angle(u, v):
        return np.degrees(np.arctan2((np.cross(u, v) * axis).sum(1), (u * v).sum(1)))

    return axis, angle(dirs[0], dirs[1]), angle(dirs[1], dirs[2])


def flex_digits(tracks, rest, *, curve, side="L", actor="A"):
    """Accent loaded fingertips without resetting palm position or grip origin.

    Each row contains (time, compression, recoil). Compression closes the
    three ulnar fingers while opposing the index. Recoil keeps the extended
    near-hand silhouette with a hooked distal pad. Both are weights [0, 1].
    """
    arc = np.asarray(curve, float)
    if (
        side not in ("L", "R")
        or arc.ndim != 2
        or arc.shape[1] != 3
        or len(arc) < 2
        or not np.all(np.diff(arc[:, 0]) > 0)
        or not np.isfinite(arc).all()
        or np.min(arc[:, 1:]) < 0
        or np.max(arc[:, 1:].sum(1)) > 1
    ):
        raise ValueError("Need ordered finger loads with combined influence in [0,1]")
    time = np.asarray(tracks["time"])
    seq = np.flatnonzero((time >= arc[0, 0]) & (time <= arc[-1, 0]))
    if not len(seq):
        return seq
    loads = PchipInterpolator(arc[:, 0], arc[:, 1:])(time[seq])
    active = loads.sum(1) > 1e-8
    ix = seq[active]
    if not len(ix):
        return ix
    comp, recoil = (
        loads[active] / np.maximum(1.0, loads[active].sum(1, keepdims=True))
    ).T
    b = _skeleton(rest)
    s = "." + side
    j = 1 if side == "L" else -1
    # Unkeyed metacarpals inherit the wrist rotation. A fresh capture may
    # omit individual distal channels as well. Materialise only the digits
    # this operator will actually animate.
    required = [f"finger{i}-{k}" + s for i in range(2, 6) for k in (1, 2, 3)]
    if not all(k in b for k in required) or actor + "_wrist" + s not in tracks:
        raise ValueError("Need a tracked wrist and four three-link fingers")
    for k in required:
        if actor + "_" + k not in tracks:
            tracks[actor + "_" + k] = np.tile([1.0, 0.0, 0.0, 0.0], (len(time), 1))
    R = _world(tracks, actor, b, ix)
    h, _ = _hand(b, s)
    palm = R["wrist" + s] @ h
    # Opposed grasp and an open reach are different load cases. Use the
    # existing bend plane and preserve each ray's independent abduction.
    # Values describe PIP, DIP, compensating MCP opening and ray roll (deg).
    pressure = (
        (58, 52, -18, 11),
        (48, 37, -9, -3),
        (47, 36, -10, -2),
        (50, 37, -9, -2),
    )
    extension = ((46, 49, -6, 13), (52, 47, -4, 9), (54, 47, -4, 8), (46, 45, -4, 6))

    def rot(ax, ang):
        return Rot.from_rotvec(ax * np.radians(ang)[:, None]).as_matrix()

    for i, (loaded, opened) in enumerate(zip(pressure, extension)):
        digit = i + 2
        names = [f"finger{digit}-{k}" + s for k in (1, 2, 3)]
        dirs = [act(R[k], unit(b[k][2] - b[k][1])) for k in names]
        axis, pip, dip = _finger_bends(dirs, -j * palm[:, :, 1])
        p_delta = (
            np.clip(loaded[0] - pip, -20, 32) * comp
            + np.clip(opened[0] - pip, -15, 17) * recoil
        )
        d_delta = (
            np.clip(loaded[1] - dip, -20, 31) * comp
            + np.clip(opened[1] - dip, -15, 30) * recoil
        )
        px = comp * loaded[2] + recoil * opened[2]
        # Roll the entire flexion plane together. Twisting only the tip
        # would break the hinge, especially in a foreshortened projection.
        swivel = comp * loaded[3] + recoil * opened[3]
        roll = rot(dirs[0], j * swivel)
        prev = R.get(b[names[0]][0], R["wrist" + s])
        update_tip = digit == 3 and actor + ":tips" + s in tracks
        if update_tip:
            tip = tracks[actor + ":hand" + s][ix].copy()
        for k, d in zip(names, [px, px + p_delta, px + p_delta + d_delta]):
            goal = roll @ rot(axis, d) @ R[k]
            key = actor + "_" + k
            q = Rot.from_matrix(prev.transpose(0, 2, 1) @ goal).as_quat()[
                :, [3, 0, 1, 2]
            ]
            tracks[key][ix] = q * np.where(
                np.sum(q * tracks[key][ix], axis=1, keepdims=True) < 0, -1, 1
            )
            prev = goal
            if update_tip:
                tip += act(goal, b[k][2] - b[k][1])
        if update_tip:
            tracks[actor + ":tips" + s][ix] = tip
    return ix
