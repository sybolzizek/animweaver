"""Blender adapter for body_tasks.local_keys and registered guide inertia."""

import numpy as np
from .blender_motion import _linear
from .groom_finish import read_uniform
from .guide_inertia import apply
from .pose_fit import pose_delta
from .shot_clock import key_times


def drive(scene, rig, tracks, prefix, frames, *, replace=True):
    from mathutils import Quaternion, Vector, Matrix

    frames = key_times(frames)  # Validate before clearing the existing action.
    if replace:
        rig.animation_data_clear()
        for pb in rig.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)

    root = rig.pose.bones["root"]
    axis = root.bone.matrix_local.to_quaternion().inverted()
    for name, value in tracks.items():
        if not name.startswith(prefix + "_"):
            continue
        joint = name[len(prefix) + 1 :]
        if joint == "move":
            for k, q in zip(frames, value):
                root.location = axis @ Vector(q)
                root.keyframe_insert(data_path="location", frame=float(k))
        else:
            for k, q in zip(frames, value):
                pose_delta(rig, joint, Quaternion(q), float(k))
    _linear(rig.animation_data.action)
    if replace:
        rig.animation_data.action.name = prefix + " • world goals"


def follow(scene, rig, tracks, prefix, frames, grooms, fps):
    """Compose solved head motion and native rest bind without re-evaluating the stage for every fibre."""
    groups = inertia_groups(rig, tracks, prefix, frames, grooms)
    return apply(scene, frames, groups, fps=fps) if groups else {}


def inertia_groups(rig, tracks, prefix, frames, grooms):
    """Construct local/world guide transforms for new or already-bound grooms."""
    import bpy

    eye = sum(np.array(rig.data.bones["eye." + s].head_local) for s in "LR") / 2
    rotation = tracks[prefix + ":matrix"]
    origin = tracks[prefix + ":eyes"]
    original = rig.data.pose_position
    try:
        rig.data.pose_position = "REST"
        bpy.context.view_layer.update()
        rest = np.array(rig.matrix_world)
        bound = [
            (ob, np.array(ob.matrix_world))
            for ob in grooms
            if ob.type == "CURVES" and ob.parent_bone == "head"
        ]
    finally:
        rig.data.pose_position = original
    pivot = rest[:3, :3] @ eye + rest[:3, 3]
    groups = []
    for ob, mat in bound:
        p, _ = read_uniform(ob)
        extent = np.linalg.norm(p[:, -1] - p[:, 0], axis=-1)
        if np.median(extent) < 0.09 and not ob.data.attributes.get("aw_guide_first"):
            continue
        mats = np.broadcast_to(np.eye(4), (len(frames), 4, 4)).copy()
        mats[:, :3, :3] = rotation @ mat[:3, :3]
        mats[:, :3, 3] = origin + rotation @ (mat[:3, 3] - pivot)
        long = np.median(extent) > 0.24
        opts = dict(
            start=0.30 if long else 0.36,
            release=0.86 if long else 0.56,
            softness=0.78 if long else 0.62,
            max_swing=0.57 if long else 0.29,
        )
        if long and np.median(p[:, 0, 1]) < np.median(p[:, -1, 1]):
            normals = np.einsum("nij,j->ni", rotation, [0, 1, 0])
            opts["support"] = (
                tracks[prefix + ":core"],
                normals,
                np.full(len(frames), 0.13),
            )
        groups.append((ob, mats, 7 if long else 3, opts))
    return groups


def render_groom(ob, ratio=0.38, points=24):
    """Temporary view LOD. Preserve native root indexing and guide attributes."""
    import bpy

    old = ob.data
    paths, radii = read_uniform(ob)
    count, t = radii.shape
    if ratio == 1 and t <= points:
        return
    rng = np.random.default_rng(163)
    idx = np.sort(rng.choice(count, max(1, round(count * ratio)), replace=False))
    ns = min(t, points)
    knot = np.rint(np.linspace(0, t - 1, ns)).astype(int)
    h = bpy.data.hair_curves.new(ob.name + " • screen")
    h.add_curves([ns] * len(idx))
    h.attributes["position"].data.foreach_set(
        "vector", np.ascontiguousarray(paths[idx][:, knot]).ravel()
    )
    h.attributes.new("radius", "FLOAT", "POINT").data.foreach_set(
        "value",
        np.ascontiguousarray(
            radii[idx][:, knot] * (ratio ** (-0.68)), dtype="f"
        ).ravel(),
    )
    for m in old.materials:
        h.materials.append(m)
    if "aw_guide_first" in old.attributes:
        if ns != t:
            raise ValueError("Resample before installing guide motion")
        a = np.empty(count, "i")
        old.attributes["aw_guide_first"].data.foreach_get("value", a)
        h.attributes.new("aw_guide_first", "INT", "CURVE").data.foreach_set(
            "value", a[idx]
        )
    ob.data = h
    ob.data.update_tag()


def protect_lens(camera, action_depth):
    """Cut through near set walls only outside the tracked action volume.

    action_depth is the maximum distance from the focus plane towards the
    camera occupied by any actor or prop, in world units. No wall visibility
    switches are needed, so reflections, indirect light and reverse angles stay.
    """

    lens = camera.data
    if action_depth <= 0 or lens.dof.focus_object or not lens.animation_data:
        raise ValueError("Need a positive action depth and keyed focus distances")
    act = lens.animation_data.action
    keys = [
        (float(k.co.x), float(k.co.y))
        for layer in act.layers
        for strip in layer.strips
        for bag in strip.channelbags
        for fc in bag.fcurves
        if fc.data_path == "dof.focus_distance"
        for k in fc.keyframe_points
    ]
    if not keys:
        raise ValueError("Missing tracked focus distance")
    near = lens.clip_start
    for frame, distance in keys:
        lens.clip_start = max(near, distance - action_depth)
        lens.keyframe_insert("clip_start", frame=frame)
    for layer in act.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for fc in bag.fcurves:
                    if fc.data_path == "clip_start":
                        for point in fc.keyframe_points:
                            point.interpolation = "LINEAR"
    return sum(d > near + action_depth for _, d in keys)


def actor_pass(scene, objects, size=(320, 180)):
    """Sparse occlusion samples in screen space, for soft atmospheric holdout.
    Meshes use evaluated geometry. Hair samples are distributed along each
    groom, not represented as a single convex cap. Does not invoke Cycles.
    """
    import bpy
    from .render_layer_bind import points

    w, h = size
    cam = scene.camera
    graph = bpy.context.evaluated_depsgraph_get()
    mat = np.asarray(cam.calc_matrix_camera(graph, x=w, y=h))
    plane = np.zeros(w * h, dtype=np.uint8)
    for obj in objects:
        if obj.hide_render or obj.type not in {"MESH", "CURVES"}:
            continue
        evaluated = obj.evaluated_get(graph)
        if obj.type == "MESH":
            local = points(evaluated, cam)
        else:
            att = evaluated.data.attributes.get("position")
            if att is None:
                continue
            xyz = np.empty(3 * len(att.data), dtype="f")
            att.data.foreach_get("vector", xyz)
            m = np.asarray(cam.matrix_world.inverted() @ evaluated.matrix_world)
            local = xyz.reshape(-1, 3)[::7] @ m[:3, :3].T + m[:3, 3]
        if not len(local):
            continue
        z = -local[:, 2]
        valid = (z > cam.data.clip_start) & (z < cam.data.clip_end)
        pts = local[valid]
        if not len(pts):
            continue
        uv = (pts @ mat[:2, :3].T + mat[:2, 3]) / z[valid, None]
        ij = np.floor((uv * [1, -1] + 1) * [w / 2, h / 2]).astype(int)
        i, j = ij.T
        ok = (i >= 0) & (i < w) & (j >= 0) & (j < h)
        plane[(j * w + i)[ok]] = 255
    return plane.reshape(h, w)
