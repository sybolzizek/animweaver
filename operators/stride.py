"""Alternating planted steps in a Z-up, -Y forward metre rig."""

import numpy as np
from .shoulder_motion import rotation
from .stance import hinge
from .paired_motion import plant_height


def travel(legs, volume, frames, steps, *, fps=24, reference_volume=0.074, braking=()):
    """Steps: side, lift, touch, route advance (leg lengths), heading degrees, clearance (leg lengths).
    Brake keys: frame, sink (leg lengths). Volume response is an editable animation prior."""
    legs = np.asarray(legs, float)
    f = np.asarray(frames, float)
    if (
        not np.isfinite(f).all()
        or f.ndim != 1
        or np.min(np.linalg.norm(np.diff(legs, axis=1), axis=-1)) <= 1e-6
    ):
        raise ValueError("Invalid leg or time samples")
    if (
        legs.shape != (2, 3, 3)
        or not np.isfinite(legs).all()
        or len(f) < 3
        or not np.all(np.diff(f) == 1)
        or not np.isfinite([volume, fps, reference_volume]).all()
        or min(volume, reference_volume, fps) <= 0
    ):
        raise ValueError("Invalid travel input")
    lengths = np.linalg.norm(np.diff(legs, axis=1), axis=-1).sum(1)
    L = lengths.mean()
    bulk = np.clip((volume / reference_volume) ** (1 / 3), 0.8, 1.25)
    n = len(f)
    start = legs[:, 2]
    feet = np.tile(start, (n, 1, 1))
    angles = np.zeros((n, 2))
    active = np.ones((n, 2), bool)
    route = start.mean(0).copy()
    sign = np.zeros(n)
    last = f[0]
    for side, a, b, advance, heading, height in steps:
        if (
            side not in ("L", "R")
            or not np.isfinite([a, b, advance, heading, height]).all()
            or not last <= a < b <= f[-1]
            or b - a < 3
            or height <= 0
        ):
            raise ValueError("Invalid step order")
        last = b
        j = "LR".index(side)
        u = np.clip((f - a) / (b - a), 0, 1)
        w = u * u * (3 - 2 * u)
        swing = (u > 0) & (u < 1)
        active[swing, j] = False
        sign[swing] = 2 * j - 1
        angle = np.radians(heading)
        R = rotation([0, 0, 1], angle)
        route += R @ np.array([0, -advance * L / bulk, 0])
        target = route + R @ np.array(
            [(1 - 2 * j) * L * 0.151 * bulk, 0, start[j, 2] - route[2]]
        )
        feet[:, j] += w[:, None] * (target - feet[-1, j])
        feet[:, j, 2] += height * L * np.sin(np.pi * u) ** 2
        angles[:, j] += w * (angle - angles[-1, j])
    # Zero-moment-point preview with free end velocity suppressed.
    A = np.diff(np.eye(n), axis=0)

    def filter_path(x, tau):
        return np.linalg.solve(np.eye(n) + (tau * fps) ** 2 * (A.T @ A), x)

    load = filter_path(sign, 0.058)
    yaw = filter_path(angles.mean(1), 0.105 * bulk)
    R = rotation([0, 0, 1], yaw)
    forward = -R[:, :, 1]
    center = feet.mean(1) + 0.5 * load[:, None] * (feet[:, 0] - feet[:, 1])
    xy = filter_path(center[:, :2], np.sqrt(L / 9.81) * bulk)
    xy -= xy[0] * np.exp(-(((f - f[0]) / (0.33 * fps)) ** 2))[:, None]
    xy += start.mean(0)[:2] * np.exp(-(((f - f[0]) / (0.33 * fps)) ** 2))[:, None]
    hip = legs[:, 0].mean(0)
    root = np.tile(hip, (n, 1))
    root[:, :2] = xy - forward[:, :2] * (hip[1] - start.mean(0)[1])
    root[:, :2] -= (
        forward[:, :2]
        * (np.linalg.norm(np.gradient(xy, axis=0), axis=1) * fps * 0.045)[:, None]
    )
    rel = (legs[:, 0] - hip) @ R.transpose(0, 2, 1)
    if braking:
        from .section_map import section_values

        root[:, 2] -= section_values(f, braking).ravel() * L * bulk
    cap = np.array([plant_height(x, h, p, lengths) for x, h, p in zip(root, rel, feet)])
    root[:, 2] = np.minimum(cap, filter_path(cap, 0.06))
    turns = np.stack([rotation([0, 0, 1], angles[:, j]) for j in range(2)], axis=1)
    out = _controls(legs, root, rel, feet, turns)
    return dict(
        rotation=R,
        root=root,
        hip=hip,
        controls=out,
        feet=feet,
        active=active,
        bulk=float(bulk),
        yaw=yaw,
    )


def apply(rig, plan, i, f, prev):
    from .rigify_fit import world_fk

    pb = rig.pose.bones
    C = plan["rotation"][i]
    h = np.asarray(pb["torso"].bone.head_local)
    delta = plan["root"][i] + C @ (h - plan["hip"]) - h

    def move():
        world_fk(rig, {"torso": C}, f, prev, {"torso": delta})

    move()
    err = plan["root"][i] - np.mean([pb["thigh_fk." + s].head[:] for s in "LR"], axis=0)
    if np.linalg.norm(err) > 1e-6:
        delta += err
        move()
    for k, key in enumerate(("thigh", "shin", "foot", "toe")):
        world_fk(
            rig,
            {
                key + "_fk." + s: plan["controls"][s][
                    min(k, len(plan["controls"][s]) - 1)
                ][i]
                for s in "LR"
            },
            f,
            prev,
        )
    for j, s in enumerate("LR"):
        if np.linalg.norm(plan["feet"][i, j] - pb["DEF-foot." + s].head) > 0.0002:
            raise ValueError(f"Lost {s} foot at {f}")


def support(skin, tri, active, fps, *, correct=False):
    """Pressure proxy using initial sole IDs and current planted footprints."""
    from .stance import volume_balance, pressure, balance

    active = np.asarray(active, bool)
    if active.shape != (len(skin), 2) or not active.any(1).all():
        raise ValueError("Need at least one support per frame")
    c = volume_balance(skin, tri, fps)["centre"]
    low = skin[0, :, 2] < skin[0, :, 2].min() + 0.005
    groups = np.array([low & (skin[0, :, 0] * s > 0) for s in [1, -1]])
    patches = [p[groups[on].any(0), :2] for p, on in zip(skin, active)]
    _, force, margin = pressure(c[:, None, :], [1.0], patches, fps)
    result = dict(margin=margin, force=force, centre=c)
    if correct:
        result["xy"] = balance(
            c[:, None, :], [1.0], patches, fps, response=0.84, margin=0.012, smooth=0.02
        )
    return result


def redirect(rig, frames, source, xy):
    """Copy the action and project corrected hips back onto the same moving foot goals."""
    import bpy
    from .blender_motion import _linear

    pb = rig.pose.bones
    legs = np.array(
        [
            [pb[k + "_fk." + s].bone.head_local[:] for k in ("thigh", "shin", "foot")]
            for s in "LR"
        ]
    )
    frames = list(frames)
    if np.shape(xy) != (len(frames), 2) or not np.isfinite(xy).all():
        raise ValueError("Invalid root correction")
    plan = dict(source)
    plan["controls"] = {}
    plan["root"] = plan["root"].copy()
    plan["root"][:, :2] += xy
    C = plan["rotation"]
    rel = (legs[:, 0] - plan["hip"]) @ C.transpose(0, 2, 1)
    lengths = np.linalg.norm(np.diff(legs, axis=1), axis=-1).sum(1)
    for i, x in enumerate(plan["root"]):
        x[2] = plant_height(x, rel[i], plan["feet"][i], lengths)
    scene = bpy.context.scene
    turns = []
    for f in frames:
        scene.frame_set(f)
        turns.append(
            [
                np.array(
                    pb["foot_fk." + s].matrix
                    @ pb["foot_fk." + s].bone.matrix_local.inverted()
                )[:3, :3]
                for s in "LR"
            ]
        )
    plan["controls"] = _controls(legs, plan["root"], rel, plan["feet"], np.array(turns))
    act = rig.animation_data.action
    act.use_fake_user = True
    rig.animation_data.action = act.copy()
    prev = {}
    for i, f in enumerate(frames):
        scene.frame_set(f)
        apply(rig, plan, i, f, prev)
    _linear(rig.animation_data.action)
    scene.frame_set(frames[0])
    return plan["root"]


def _controls(legs, root, rel, feet, turns):
    out = {}
    for j, s in enumerate("LR"):
        ankle = feet[:, j]
        pivot = root + rel[:, j]
        turn = turns[:, j]
        axis = legs[j, 2] - legs[j, 0]
        bend = legs[j, 1] - legs[j, 0]
        pole = bend - axis * (axis @ bend) / (axis @ axis)
        if np.linalg.norm(pole) < 1e-6:
            pole = np.array([0, -1, 0])
        knee, tip, thigh, shin = hinge(
            legs[j],
            pivot,
            ankle,
            turn @ pole,
            rest_pole=pole,
            flex=(0, np.radians(145)),
        )
        if np.max(np.linalg.norm(tip - ankle, axis=1)) > 0.0001:
            raise ValueError("Unreachable swing")
        out[s] = (thigh, shin, turn)
    return out
