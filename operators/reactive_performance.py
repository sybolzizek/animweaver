"""Shot-level reactive eyeline and cervical support on an already rigged actor."""

import numpy as np
from . import baked_eyeline as be
from .animated_socket import ramp
from .dressed_detail import array


def attention(
    scene,
    rig,
    face,
    films,
    followers,
    bone,
    closures,
    samples,
    primary,
    secondary,
    beats,
    *,
    turn_limit=17.0,
    blink=0.19,
):
    """Retarget animated gaze and skin together. The four beats define acquisition and release."""
    import bpy
    from mathutils import Vector

    pairs, shells = be.resume_gaze(face, films, rig, bone)
    rest = array(face.data.vertices, "co")
    edges = array(face.data.edges, "vertices", 2, "i")
    fields = be.slide_closure(rest, edges, closures, shells)
    a, c, d, z = beats
    if not a < c < d < z:
        raise ValueError("Unordered attention beats")
    schedule = [[], []]
    trace = []
    span = (pairs[0][3] - pairs[1][3]).length
    for f in samples:
        scene.frame_set(int(f), subframe=f - int(f))
        joint = rig.pose.bones[bone]
        move = rig.matrix_world @ joint.matrix @ joint.bone.matrix_local.inverted()
        mid = move @ ((pairs[0][3] + pairs[1][3]) * 0.5)
        front = (move.to_quaternion() @ Vector((0, -1, 0))).normalized()
        acquire = float(ramp((f - a) / (c - a)))
        exit = float(ramp((f - d) / (z - d)))
        point = be.fixation(
            mid, primary(), secondary(), front, acquire, exit, min_distance=span * 22
        )
        be.gaze(pairs, rig, bone, point, f, limit=turn_limit, weight=0.89)
        for j, side in enumerate([-1, 1]):
            phase = f + 0.13 * side
            # Small settling squint on the initial fixation, full shield at closest approach.
            first = ramp((phase - samples[0]) / (0.55 * (samples[1] - samples[0]) * 10))
            blink_in = float(ramp((phase - c) / (d - c)))
            open_up = float(ramp((phase - d) / (z - d)))
            t = 0.034 + 0.054 * first * (
                1.0 - float(ramp((phase - samples[0] - 2) / 3))
            )
            t += blink * (1.0 + 0.046 * side) * blink_in * (1.0 - open_up)
            schedule[j].append((f, t))
        bpy.context.view_layer.update()
        axes = [
            (pivot.rotation_quaternion @ axis).normalized()
            for pivot, _, _, _, axis in pairs
        ]
        trace.append([f, *list(axes[0]), *list(axes[1]), schedule[0][-1][1]])
    be.couple_lids(face, rig, bone, followers, fields, schedule, replace=True)
    return trace


def counterpose(
    scene,
    rig,
    samples,
    guard,
    *,
    chest="DEF-spine.003",
    skull="DEF-spine.006",
    gain=0.105,
):
    """Let the threatened shoulder roll up/forward as the head slips to the other side.

    Sample the whole donor take before writing. Rigify controls must be in FK.
    """
    from .rigify_fit import world_fk
    from mathutils import Vector

    cached = []
    ctrls = ["shoulder.L", "shoulder.R"]
    for f in samples:
        scene.frame_set(f)
        base = rig.pose.bones[chest]
        r = (base.matrix @ base.bone.matrix_local.inverted()).to_quaternion()
        up = r @ Vector((0, 0, 1))
        forward = r @ Vector((0, -1, 0))
        lean = (
            (rig.pose.bones[skull].tail - base.tail)
            .normalized()
            .dot(r @ Vector((1, 0, 0)))
        )
        poses = {}
        for name, s in zip(ctrls, [1.0, -1.0]):
            pb = rig.pose.bones[name]
            v = (pb.tail - pb.head).normalized()
            load = float(guard(f)) * np.clip(0.58 - 1.6 * s * lean, 0.14, 1.14)
            response = v.rotation_difference(
                (v + (up + 0.63 * forward) * float(gain * load)).normalized()
            )
            poses[name] = np.array(
                (
                    response
                    @ pb.matrix.to_quaternion()
                    @ pb.bone.matrix_local.to_quaternion().inverted()
                ).to_matrix()
            )
        cached.append((f, poses))
    previous = {}
    for f, poses in cached:
        scene.frame_set(f)
        world_fk(rig, poses, f, previous)
