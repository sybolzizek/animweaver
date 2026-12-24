"""Recover the changing support of a two-hand prop without changing its grip."""

import math

import numpy as np


def rebalance(
    scene,
    rig,
    data,
    surfaces,
    frames,
    load,
    *,
    relax=0.65,
    compression="Elbow compression",
    release=None,
):
    from mathutils import Vector
    from .contact_dock import orientation
    from .hand_reach import pose

    if not 0 <= relax <= 1:
        raise ValueError("Invalid elbow weight")
    frames = tuple(frames)
    captured = {}
    for f in frames:
        scene.frame_set(f)
        captured[f] = {
            s: (
                [rig.pose.bones[s + str(i)].head.copy() for i in range(3)],
                orientation(rig, data, s),
            )
            for s in "RL"
        }

    def channel(label, val, f):
        for obj in surfaces:
            keys = obj.data.shape_keys
            k = keys.key_blocks.get(label) if keys else None
            if k:
                k.value = float(np.clip(val, k.slider_min, k.slider_max))
                k.keyframe_insert("value", frame=f)

    trace = {}
    for f in frames:
        scene.frame_set(f)
        g = rig.matrix_world.to_quaternion().inverted() @ Vector((0, 0, -1))
        push, brake = load(f)
        result = {}
        for i, side in enumerate("RL"):
            (a, m, w), Q = captured[f][side]
            arm = (m - a).length
            fore = (w - m).length
            # Keep the attachment frame and palm exact. Rest lengths set the
            # limit of clavicle travel. Elevated wrists retain some abduction.
            outward = (a - captured[f]["LR"[i]][0][0]).normalized()
            flex = np.clip(1 - (w - a).length / (arm + fore), 0.0, 1.0)
            lit = np.clip(flex / 0.56, 0, 1)
            impulse = (1 - 2 * i) * (push - brake)
            weight = np.clip(relax * (0.48 + 0.46 * lit) + 0.16 * impulse, 0.12, 0.88)
            adj = (
                g * (0.055 * (1 - lit) - 0.026 * lit) + outward * (0.022 * impulse)
            ) * arm
            base = a + adj
            if (base - w).length >= 0.999 * (arm + fore):
                base = a
            direction = (
                (m - a).normalized().lerp((g + 0.16 * outward).normalized(), weight)
            )
            moved = dict(data)
            moved[side + "joints"] = (
                np.asarray(data[side + "joints"])
                + np.asarray(base)
                - data[side + "joints"][0]
            )
            if release is None:
                elbow = pose(rig, moved, side, f, w, direction, Q)
            else:
                base, w, direction, Q, stretch = release.solve(
                    rig, data, side, f, captured, g, base, outward, push, brake
                )
                elbow = pose(
                    rig, data, side, f, w, direction, Q, origin=base, stretch=stretch
                )
            elevation = (elbow - base).normalized().dot(-g)
            bend = (elbow - base).normalized().dot((w - elbow).normalized())
            tension = 0.5 * (1.0 - bend)
            # Shape-key bases are the paired opposed lifts and signed axial
            # compression produced by wear_bind.ShoulderTrack.
            strength = (1 - 2 * i) * (
                0.21 + 0.62 * (elevation + 1.0) + 0.14 * lit
            ) + 0.33 * (push - brake)
            channel("Clavicle " + str(i), strength, f)
            channel(
                "Section volume " + str(i), (-1 if not i else 1) * 0.002 * tension, f
            )
            if i == 0:
                channel(compression, tension, f)
            result[side] = [list(elbow), float(tension), float(strength), list(w)]
        if release is not None:
            release.after(f)
        trace[f] = result
    return trace


def fraction(f, a, b):
    if b <= a:
        raise ValueError("Non-increasing release beats")
    k = min(max((f - a) / (b - a), 0.0), 1.0)
    return k * k * (3 - 2 * k)


class FreeCarry:
    """Exit a contact with independent arm timing, inertia and grip transfer.

    Targets are in a moving thorax frame; the free swing is gravity-relative.
    A short post-plant recoil keeps the elbows off the ribs at deceleration.
    """

    def __init__(self, beats, *, stretch=(1.0, 1.0), width=1.0, grips=(), swing=1.0):
        if min(stretch) <= 0 or width <= 0:
            raise ValueError("Invalid body scale")
        self.beats, self.stretch, self.width = beats, stretch, width
        self.grips = grips
        self.swing = swing

    def after(self, f):
        if self.grips:
            import bpy

            bpy.context.view_layer.update()
        for grip in self.grips:
            grip.seat_prop(f)

    def solve(self, rig, data, side, f, source, g, base, outward, push, brake):
        from mathutils import Vector, Quaternion

        start, down, settle = self.beats[side]
        if not start < down < settle:
            raise ValueError("Overlapping release beats")
        u = fraction(f, start, down)
        lag = fraction(f, start + 1, down + 2)
        settle_w = fraction(f, down, settle)
        (A, E, W), Q = source[min(f, start)][side]
        arm, fore, hand = map(Vector, data[side + "joints"])
        length = (arm - fore).length * self.stretch[0] + (
            fore - hand
        ).length * self.stretch[1]
        # Keep a stable shoulder width. Let shoulders settle once the
        # elevated hand is no longer supporting the contact.
        reach = (arm - Vector(data[("L" if side == "R" else "R") + "joints"][0])).length
        base += outward * (self.width - 1.0) * 0.5 * reach
        base += g * (0.019 + 0.016 * u) * length
        z = Vector((0, 0, 1))
        forward = Vector((0, -1, 0))
        # Shoulder plane follows the thorax; wrist follows gravity and lags
        # behind the translation. Sweep the free hand around the rib cage.
        pause = math.sin(math.pi * u)
        recoil = math.sin(math.pi * settle_w) * (1.0 - settle_w)
        motion = self.swing * (push - 0.85 * brake)
        if side == "R":
            away = 0.162 + 0.112 * push + 0.048 * brake
            drop = 0.822 + 0.119 * settle_w
            lead = 0.263 + 0.115 * motion - 0.174 * settle_w
        else:
            away = 0.169 + 0.212 * push + 0.048 * brake
            drop = 0.908 + 0.052 * settle_w - 0.088 * push
            lead = 0.079 + 0.353 * motion - 0.042 * settle_w
        lower = (
            g.lerp(-z, 0.42) * drop + forward * (lead + 0.068 * recoil) + outward * away
        )
        # Avoid a straight elbow singularity in relaxed carriage.
        dest = base + lower * length
        wrist = W.lerp(dest, u) + length * pause * (outward * 0.148 + forward * 0.277)
        diff = wrist - base
        if diff.length > 0.979 * length:
            wrist = base + diff.normalized() * (0.979 * length)
        # Resting wrists follow the forearm. Maintain the captured radial
        # twist; do not rotate the grip around a world axis.
        rest_axis = Q @ Vector((1, 0, 0))
        carry = (
            g * 0.92 + forward * (0.15 + 0.47 * lead) - outward * 0.20
        ).normalized()
        q = rest_axis.rotation_difference(carry)
        rotation = Quaternion().slerp(q, lag) @ Q
        # Aim the elbow down and slightly out at contact. The guide then
        # travels behind the trunk to prevent a pole flip as the hand drops.
        pole = (g + outward * 0.56).lerp(-forward + outward * 0.39 + g * 0.16, u)
        return base, wrist, pole, rotation, self.stretch


def counterturn(
    scene, carrier, neck, frames, beats, drive, *, yaw=0.20, pitch=0.13, level=0.85
):
    """Unlock a neck rigidly attached to a carried torso, keeping entry frames intact.
    The cervical rotation is converted back through the bone's rest axes.
    """
    from mathutils import Vector, Quaternion

    release, scan, plant, stop, focus = beats
    if not release < scan < plant < stop < focus:
        raise ValueError("Invalid eye-line beats")
    scene.frame_set(release)
    base = carrier.rotation_euler.copy()
    rest = neck.rotation_quaternion.copy()
    basis = neck.bone.matrix_local.to_quaternion()
    x, y, z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
    prev = rest.copy()
    for f in frames:
        scene.frame_set(f)
        lift = fraction(f, release, scan)
        settle = fraction(f, plant, stop)
        lock = fraction(f, stop, focus)
        drive_w, brake = drive(f)
        engage = drive_w - 0.72 * brake
        breath = math.sin((f - stop) * 0.155) * settle
        # Release the shrug and allow opposing rotation of the thorax.
        angles = base.copy()
        angles.z += yaw * (0.46 * lift + 0.93 * engage - 0.94 * settle)
        angles.x += pitch * (
            -0.43 * lift
            - 0.49 * drive_w
            - 0.33 * brake
            + 0.51 * settle
            + 0.032 * breath
        )
        angles.y += -0.85 * level * base.y * lift + 0.024 * engage - 0.026 * settle
        carrier.rotation_euler = angles
        carrier.keyframe_insert("rotation_euler", frame=f)
        look = fraction(f, release, scan - 1) - 0.81 * settle - 0.5 * lock
        desired = (
            Quaternion(z, yaw * (1.1 * look - 0.54 * engage))
            @ Quaternion(
                x, pitch * (0.71 * lift - 0.58 * brake - 0.87 * lock + 0.065 * breath)
            )
            @ Quaternion(y, 0.061 * engage - 0.041 * lock)
        )
        offset = angles.to_quaternion().inverted() @ base.to_quaternion() @ desired
        q = basis.inverted() @ offset @ basis @ rest
        q.make_compatible(prev)
        neck.rotation_quaternion = q
        neck.keyframe_insert("rotation_quaternion", frame=f)
        prev = q.copy()


def extinguish(scene, objects, light, start, end, frames):
    """Preserve all existing ignition and flicker keys up to release."""
    frames = [f for f in frames if f >= start]
    values = {}
    for f in frames:
        scene.frame_set(f)
        values[f] = [x.scale.copy() for x in objects], light.energy
    for f, (sizes, power) in values.items():
        strength = 1 - fraction(f, start, end)
        for x, scale in zip(objects, sizes):
            x.scale = scale * max(0.001, strength)
            x.keyframe_insert("scale", frame=f)
        light.energy = power * strength
        light.keyframe_insert("energy", frame=f)


def catch_balance(scene, rig, data, frames, takeoff, prop, side, *, swing=0.77):
    """Recover an opposing swing and limit wrist break after prop release.

    Read the animated hand orientation from the previous contact solve. Align
    the palm axis to the actual two-bone reach as the elbow straightens.
    Preserve grip roll and exact end contacts. Applies to independent sockets.
    """
    from .contact_dock import GraspTransfer, orientation
    from .hand_reach import pose
    from mathutils import Vector, Quaternion
    import bpy

    frames = tuple(frames)
    scene.frame_set(frames[0])
    seat = GraspTransfer(rig, data, side, prop=prop)
    report = {}
    for f in frames:
        scene.frame_set(f)
        state = takeoff.get(f, {})
        push = state.get("push", 0.0)
        brake = state.get("brake", 0.0)
        weight = min(1.0, push + brake) * fraction(f, frames[0], frames[0] + 8)
        keys = {}
        g = rig.matrix_world.to_quaternion().inverted() @ Vector((0, 0, -1))
        forward = Vector((0, -1, 0))
        for arm in "RL":
            if not weight:
                continue
            links = [rig.pose.bones[arm + str(i)] for i in range(3)]
            a, e, w = [i.head.copy() for i in links]
            Q = orientation(rig, data, arm)
            stretch = tuple(k.scale.y for k in links[:2])
            out = Vector((-1 if arm == "R" else 1, 0, 0))
            length = (a - e).length + (w - e).length
            # Trailing hand retains a bent elbow and sweeps across the
            # ribs. The far arm lags behind then opens on arrest.
            if arm == side:
                drift = (
                    forward * (0.262 * push + 0.10 * brake)
                    - out * (0.275 * push - 0.097 * brake)
                    - g * (0.322 * push + 0.073 * brake)
                )
            else:
                drift = (
                    forward * (-0.32 * push + 0.10 * brake)
                    + out * (0.08 * push + 0.136 * brake)
                    - g * (0.133 * push + 0.096 * brake)
                )
            goal = w + drift * (weight * swing * length)
            delta = goal - a
            if delta.length > length * 0.984:
                goal = a + delta.normalized() * (length * 0.984)
            guide = (e - a).normalized()
            # Preserve the old elbow side under a large change of axis.
            guide = (w - a).rotation_difference(goal - a) @ guide
            elbow = pose(
                rig, data, arm, None, goal, guide, Q, origin=a, stretch=stretch
            )
            axis = Q @ Vector((1, 0, 0))
            line = (goal - elbow).normalized()
            theta = axis.angle(line)
            freedom = math.radians(24 if arm == side else 13)
            attenuation = weight * max(0, 1.0 - freedom / max(theta, 1.0e-6))
            q = Quaternion().slerp(axis.rotation_difference(line), attenuation) @ Q
            elbow = pose(rig, data, arm, f, goal, guide, q, origin=a, stretch=stretch)
            keys[arm] = [
                list(elbow),
                list(goal),
                float(theta),
                float((q @ Vector((1, 0, 0))).angle(line)),
            ]
        if keys:
            bpy.context.view_layer.update()
            seat.seat_prop(f)
        report[f] = keys
    return report
