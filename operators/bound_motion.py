"""Contact-to-contact lateral travel on an existing two-footed FK performance.

Only landing and departure poses are inputs. Positions are measured in the
rig's metric (+Z up) frame. The source shoulder, hand and prop actions remain
live. No sampled pose library or external physics package is required.
"""

import math
import numpy as np
from .paired_motion import plant_height, flight


def ramp(x):
    u = min(1.0, max(0.0, x))
    return u * u * (3 - 2 * u)


def burst(f, start, push, land, end, *, collection=0.0):
    """Unit distance with a constant velocity airborne interval and C1 joins."""
    if not start < push < land < end:
        raise ValueError("Expected gathering, takeoff, landing, settlement")
    gather, recover = push - start, end - land
    a, b = push - 0.48 * gather, land + 0.48 * recover
    if not 0 <= collection <= 1:
        raise ValueError("Invalid support collection")
    # In a brisk skip, collect the COM over the lead ankle by touchdown.
    # Keep the flight exactly linear in the ground plane; limit both tails.
    a += 0.18 * gather * collection
    b -= 0.26 * recover * collection
    speed = 2 / (b - a + land - push)
    if f < push:
        return speed * 0.5 * max(0, f - a) ** 2 / (push - a)
    if f <= land:
        return speed * (0.5 * (push - a) + f - push)
    return 1 - speed * 0.5 * max(0, b - f) ** 2 / (b - land)


def plan_step(
    start, end, hips, feet, lead, beats, fps=24, *, compact=0.0, collection=0.0
):
    """Return root, ankles, rotation phase per ankle, load and braking."""
    a, p, landing, b = beats
    if not 0 <= compact <= 1:
        raise ValueError("compact must be a unit weight")
    if not a < p < landing < b or fps <= 0 or lead not in (0, 1):
        raise ValueError("Invalid step interval, fps or leading leg")
    hips, feet = np.array(hips, float), np.array(feet, float)
    if (
        hips.shape != (2, 3)
        or feet.shape != (2, 2, 3)
        or not all(np.isfinite(x).all() for x in (hips, feet))
    ):
        raise ValueError("Expected two finite pelvis points and ankle pairs")
    if start < a or end > b or start > end:
        raise ValueError("Requested range exceeds step")
    size = (hips[:, 2] - feet[:, :, 2].mean(axis=1)).mean()
    if size <= 0:
        raise ValueError("Expected an upright rig")
    for f in range(start, end + 1):
        phase = burst(f, a, p, landing, b, collection=collection)
        root = hips[0] * (1 - phase) + hips[1] * phase
        pre = ramp((f - a) / (p - a))
        post = ramp((b - f) / (b - landing))
        spring = pre * post
        drive = ramp((f - a) / (0.76 * (p - a))) * (
            1 - ramp((f - (p + landing) * 0.5) / (landing - p))
        )
        brake = ramp((f - p) / (landing - p)) * (
            1 - ramp((f - landing) / (0.88 * (b - landing)))
        )
        if f <= p:
            sink = 0.22 * ramp((f - a) / (0.65 * (p - a))) - 0.082 * ramp(
                (f - (p - 0.35 * (p - a))) / (0.35 * (p - a))
            )
        elif f <= landing:
            sink = (
                0.138
                - flight(0.0, 0.0, (f - p) / (landing - p), (landing - p) / fps) / size
            )
        else:
            sink = (0.138 + 0.08 * ramp((f - landing) / (0.26 * (b - landing)))) * (
                1 - ramp((f - landing - 0.26 * (b - landing)) / (0.74 * (b - landing)))
            )
        root[2] -= size * sink * (1 - 0.51 * compact)
        ankles = []
        for i in range(2):
            t = min(
                1.0,
                max(
                    0.0,
                    (f - p + 0.55 * (p - a)) / (landing - p + 0.55 * (p - a))
                    if i == lead
                    else (f - p) / (landing - p + 0.55 * (b - landing)),
                ),
            )
            u = ramp(t)
            # A swinging leg travels with the pelvis until it must plant.
            # Blend in its moving hip frame so a long bound does not become a split.
            u += (phase - u) * 0.74 * math.sin(math.pi * t) ** 2
            if compact:
                # For a low lateral skip, collect the free leg under the
                # projected pelvis instead of reaching ahead for a wide brace.
                enter, leave = (
                    (p - 0.39 * (p - a), landing)
                    if i == lead
                    else (p, landing + 0.33 * (b - landing))
                )
                w = ramp((f - enter) / (leave - enter))
                close = w + 0.88 * math.sin(math.pi * w) ** 0.65 * (phase - w)
                u = u * (1 - compact) + close * compact
            foot = feet[0, i] * (1 - u) + feet[1, i] * u
            lift = math.sin(math.pi * t) ** 2
            foot[2] += (
                size * lift * (0.125 if i == lead else 0.168) * (1 - 0.49 * compact)
            )
            ankles.append((foot, u, lift))
        yield f, phase, root, ankles, drive, brake, spring


def reachable_arc(plans, offsets, lengths, beats, *, fps=24):
    """Constrain planted endpoints first. During flight the pelvis follows
    a ballistic arc. Only unplanted feet may be drawn in for clearance.
    """
    _, p, landing, _ = beats
    frames = {row[0]: row for row in plans}
    for f, _, root, legs, _, _, low in frames.values():
        if p < f < landing:
            continue
        stance = np.array([item[2] <= 1.0e-9 for item in legs])
        if stance.any():
            feet = np.array([v[0] for v in legs])
            root[2] = plant_height(
                root,
                offsets[f][stance],
                feet[stance],
                lengths[stance] * (1 - 0.018 * low),
            )
    if p not in frames or landing not in frames:
        raise ValueError("Launch and landing are required")
    z0 = frames[p][2][2]
    z1 = frames[landing][2][2]
    # When the planted leg limits the height at touchdown, compress into
    # the supporting leg. Never rebound one frame after a long stride.
    depth = max(0.0, frames[landing + 1][2][2] - z1) if landing + 1 in frames else 0.0
    if depth:
        settle = max(2, round((beats[-1] - landing) * 0.29))
        trough = min(
            z1 - 0.52 * depth,
            min(
                frames[j][2][2]
                for j in range(landing, min(landing + settle, max(frames)) + 1)
            ),
        )
        for j in range(landing + 1, min(landing + settle * 2, max(frames)) + 1):
            w = (j - landing) / settle
            ceiling = (
                trough + (z1 - trough) * (1.0 - w) ** 2
                if w <= 1
                else trough + (frames[j][2][2] - trough) * ramp(w - 1)
            )
            frames[j][2][2] = min(frames[j][2][2], ceiling)
    for f, _, root, legs, _, _, low in frames.values():
        if p < f < landing:
            root[2] = flight(z0, z1, (f - p) / (landing - p), (landing - p) / fps)
        for i, (ankle, phase, lift) in enumerate(legs):
            if lift <= 1e-9:
                continue
            pivot = root + offsets[f][i]
            delta = ankle - pivot
            # Keep vertical clearance. Allocate space to knee flexion with a
            # smooth lower envelope rather than snapping to a straight leg.
            length = lengths[i] * (1 - 0.018 * low - 0.058 * lift)
            limit = math.sqrt(max(0, length**2 - delta[2] ** 2))
            dist = np.linalg.norm(delta[:2])
            feather = 0.084 * lengths[i] * lift
            correction = 0.5 * ((dist - limit) + math.hypot(dist - limit, feather))
            if dist > 1.0e-8:
                ankle[:2] -= delta[:2] * min(1.0, correction / dist)
            if abs(delta[2]) > length:
                ankle[2] = pivot[2] + math.copysign(length, delta[2])
    return list(frames.values())


def bound(
    scene, rig, beats, *, fps=None, lean=0.22, turn=0.15, compact=0.0, collection=0.0
):
    """Bake a loaded sidestep with single flight, no planted-foot interpolation."""
    from .rigify_targets import bake_targets
    from mathutils import Matrix, Vector

    pb = rig.pose.bones

    def capture(f):
        scene.frame_set(f)

        def delta(name):
            b = pb[name]
            return (b.matrix @ b.bone.matrix_local.inverted()).to_quaternion()

        root = np.mean([pb["thigh_fk." + s].head[:] for s in "LR"], axis=0)
        feet = np.array([pb["foot_fk." + s].head[:] for s in "LR"])
        rotations = {
            n: delta(n) for n in ["torso", "chest", "head", "foot_fk.L", "foot_fk.R"]
        }
        return root, feet, rotations

    a, p, landing, b = beats
    src = capture(a)
    old = {k: v.rotation_quaternion.copy() for k, v in pb.items()}
    dst = capture(b)
    rest = np.array(
        [
            [pb[w + "_fk." + s].bone.head_local[:] for w in ("thigh", "shin", "foot")]
            for s in "LR"
        ]
    )
    offsets = rest[:, 0] - rest[:, 0].mean(0)
    lengths = np.linalg.norm(np.diff(rest, axis=1), axis=-1).sum(1)
    z = Vector((0, 0, 1))
    travel = Vector(dst[0] - src[0])
    travel.z = 0
    if travel.length < 1e-4:
        raise ValueError("No horizontal displacement")
    travel.normalize()
    lead = int(np.argmax(src[1] @ np.array(travel)))
    sign = 1 if lead == 0 else -1

    def rot(axis, t):
        return Matrix.Rotation(t, 3, axis).to_quaternion()

    def mat(q):
        return np.asarray(q.to_matrix(), float)

    report = {}
    rate = fps or scene.render.fps / scene.render.fps_base
    plans = list(
        plan_step(
            a + 1,
            b - 1,
            [src[0], dst[0]],
            [src[1], dst[1]],
            lead,
            beats,
            rate,
            compact=compact,
            collection=collection,
        )
    )

    def blend(name, w):
        return src[2][name].slerp(dst[2][name], w)

    def pelvis(f, drive, brake):
        return rot(z, turn * sign * (drive - 0.74 * brake)) @ blend(
            "torso", ramp((f - a) / (b - a))
        )

    offset_track = {
        f: offsets @ mat(pelvis(f, d, e)).T for f, _, _, _, d, e, _ in plans
    }
    for f, u, root, legs, drive, brake, low in reachable_arc(
        plans, offset_track, lengths, beats, fps=rate
    ):
        scene.frame_set(f)
        weight = ramp((f - a) / (b - a))
        yaw = turn * sign * (drive - 0.74 * brake)
        hip = pelvis(f, drive, brake)
        forward = hip @ Vector((0, -1, 0))
        forward.z = 0
        forward.normalize()
        bias = (
            rot(z.cross(travel), lean * (drive - 0.72 * brake))
            @ rot(z.cross(forward), (0.14 - 0.07 * compact) * low)
            @ rot(z, -0.62 * yaw)
        )
        chest = bias @ blend("chest", weight)
        head = bias.slerp(rot(z, 0), 0.43) @ blend("head", weight)
        off = offset_track[f]
        goals = {}
        for i, s in enumerate("LR"):
            foot, w, lift = legs[i]
            outside = hip @ Vector((1 if i == 0 else -1, 0, 0))
            pole = forward + outside * (0.24 + 0.13 * low)
            q = rot(z.cross(forward), (0.19 if i != lead else -0.055) * lift) @ blend(
                "foot_fk." + s, w
            )
            goals[(s, "leg")] = foot, root + off[i] + np.asarray(pole), mat(q)
        err = bake_targets(
            rig, f, old, root, mat(hip), mat(chest), mat(head), {}, goals
        )
        report[f] = dict(
            phase=u,
            load=low,
            push=drive,
            brake=brake,
            error=max(err.values()),
            root=root.tolist(),
        )
    return report
