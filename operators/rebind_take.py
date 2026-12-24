"""Transport legacy world-space secondary layers to a replacement rig action."""


def attach(obj, rig, bone):
    import bpy

    world = obj.matrix_world.copy()
    obj.animation_data_clear()
    obj.constraints.clear()
    obj.parent = rig
    obj.parent_type = "BONE"
    obj.parent_bone = bone
    bpy.context.view_layer.update()
    obj.matrix_world = world


def lock_orientation(rig, control, rotation, weight, frame, previous):
    import numpy as np
    from .rigify_fit import world_fk

    pb = rig.pose.bones[control]
    q = pb.matrix.to_quaternion().slerp(rotation.to_quaternion(), float(weight))
    delta = (
        q.to_matrix() @ pb.bone.matrix_local.to_quaternion().to_matrix().transposed()
    )
    world_fk(rig, {control: np.array(delta)}, frame, previous)

def connect_fk(actor, source, destination, exit_frames, entry_frames):
    """Conform the end of a baked, single-slot FK take to another take on the same rig.
    Preserve source keys outside the transition; take shortest paths for rotations.
    """
    from mathutils import Quaternion

    a, b = exit_frames
    c, d = entry_frames
    if a >= b or c > d:
        raise ValueError("Invalid transition")

    def channels(act):
        bag = act.layers[0].strips[0].channelbags[0]
        return {(x.data_path, x.array_index): x for x in bag.fcurves}

    result = source.copy()
    result.name = source.name + " to " + destination.name
    out, first, last = map(channels, (result, source, destination))
    matched = set(first) & set(last)
    if not matched:
        raise ValueError("No common action channels")
    rot = {name for name, i in matched if name.endswith("rotation_quaternion")}
    if any((name, i) not in matched for name in rot for i in range(4)):
        raise ValueError("Incomplete quaternion channel")

    def read(table, name, t):
        return Quaternion(
            tuple(table[name, i].evaluate(t) for i in range(4))
        ).normalized()

    prev = {name: read(first, name, a) for name in rot}
    for f in range(a + 1, b + 1):
        k = (f - a) / (b - a)
        t = c + k * (d - c)
        m = k**2 * (3 - 2 * k)
        for name in rot:
            value = read(first, name, f).slerp(read(last, name, t), m)
            value.make_compatible(prev[name])
            prev[name] = value
            for i, v in enumerate(value):
                out[name, i].keyframe_points.insert(f, v, options={"FAST"})
        for key in matched:
            if key[0] in rot:
                continue
            v = first[key].evaluate(f) * (1 - m) + last[key].evaluate(t) * m
            out[key].keyframe_points.insert(f, float(v), options={"FAST"})
    for curve in out.values():
        curve.update()
    actor.animation_data_create()
    actor.animation_data.action = result
    actor.animation_data.action_slot = result.slots[0]
    return result


def cut_camera(scene, frame, points):
    """Explicit camera marker evaluation also works in background Blender."""
    import bpy
    from mathutils import Vector
    from bpy_extras.object_utils import world_to_camera_view

    marker = max(
        (m for m in scene.timeline_markers if m.camera and m.frame <= frame),
        key=lambda m: m.frame,
    )
    scene.camera = marker.camera
    bpy.context.view_layer.update()
    lens = marker.camera.data
    projection = [world_to_camera_view(scene, marker.camera, Vector(p)) for p in points]
    depths = [p.z for p in projection]
    if min(depths) <= 0:
        raise ValueError("Camera behind subject")
    lens.dof.focus_object = None
    lens.dof.focus_distance = sum(depths) / len(depths)
    lens.dof.keyframe_insert("focus_distance", frame=frame)
    return projection


def overlay_pose(rig, pose, controls, sample, weight):
    """Blend only common local rotations, leave root and all supporting contacts alone."""
    from mathutils import Quaternion
    import bpy

    action = rig.animation_data.action

    def groups(action):
        q = {}
        for c in action.layers[0].strips[0].channelbags[0].fcurves:
            if c.data_path.endswith("rotation_quaternion"):
                q.setdefault(c.data_path, {})[c.array_index] = c
        return q

    base, ref = groups(action), groups(pose)
    changed = []

    def read(curves, t):
        return Quaternion([curves[i].evaluate(t) for i in range(4)]).normalized()

    for name in controls:
        pb = rig.pose.bones.get(name)
        if pb is None:
            continue
        path = pb.path_from_id("rotation_quaternion")
        if path not in ref or path not in base:
            continue
        results = {}
        for f, amp in weight.items():
            q = read(base[path], f)
            r = q.slerp(read(ref[path], sample(f)), min(1, max(0, amp)))
            r.make_compatible(q)
            results[f] = r
        for i, c in base[path].items():
            for f, r in results.items():
                c.keyframe_points.insert(f, r[i], options={"FAST"})
            c.update()
        changed.append(name)
    rig.update_tag()
    bpy.context.view_layer.update()
    return changed


def pitch_to_mark(rig, control, point, frame, gain, previous, prop=None, hand=None):
    """Load the upper spine toward a world mark. Carry an animated hand prop with it."""
    import math
    from mathutils import Vector, Matrix
    import numpy as np
    from .rigify_fit import world_fk

    pb = rig.pose.bones[control]
    marker = rig.matrix_world.inverted() @ Vector(point) - pb.head
    axis = Vector((0, 0, 1)).cross(marker)
    if axis.length < 1.0e-5:
        return
    if prop:
        if not hand:
            raise ValueError("Contact bone required")
        local = (
            rig.matrix_world @ rig.pose.bones[hand].matrix
        ).inverted() @ prop.matrix_world
    q = (
        Matrix.Rotation(math.radians(gain), 3, axis.normalized())
        @ pb.matrix.to_quaternion().to_matrix()
    )
    delta = q @ pb.bone.matrix_local.to_quaternion().to_matrix().transposed()
    world_fk(rig, {control: np.array(delta)}, frame, previous)
    if prop:
        prop.matrix_world = rig.matrix_world @ rig.pose.bones[hand].matrix @ local
        for key in (
            "location",
            "rotation_quaternion"
            if prop.rotation_mode == "QUATERNION"
            else "rotation_euler",
        ):
            prop.keyframe_insert(key, frame=frame)
