"""Blender bridge for one rest-space solve, skinned garments and native fabric guides."""

import numpy as np
from .full_body import Body
from .costume_bind import attach, bind
from .pose_fit import pose_delta


def from_rig(rig, active):
    return Body(
        {
            b.name: (
                b.parent.name if b.parent else None,
                b.head_local[:],
                b.tail_local[:],
            )
            for b in rig.data.bones
        },
        active,
    )


def key_poses(rig, body, poses, start=1, *, glides=None):
    """Bake to a rest-initialized, unconstrained FK armature, one sample per frame."""
    from mathutils import Quaternion, Vector
    from .blender_motion import _linear

    poses, slides = body.sequence(poses, glides)
    pb = rig.pose.bones
    root = pb[body.names[0]]
    rest = from_rig(rig, body.names)
    if (
        rest.names != body.names
        or not np.array_equal(rest.parent, body.parent)
        or not np.allclose(rest.base, body.base, atol=1e-6)
    ):
        raise ValueError("Pose hierarchy mismatch")
    if any(
        b.constraints
        or not b.bone.use_inherit_rotation
        or not np.allclose(b.matrix_basis, np.eye(4), atol=1e-5)
        for b in pb
    ):
        raise ValueError("Use a neutral FK armature")
    if rig.animation_data and rig.animation_data.action:
        raise ValueError("Refusing to modify existing action")
    # A Body.shifted() carries static offsets in addition to animated glides.
    for i, name in enumerate(body.names[1:], 1):
        delta = body.offset[i] - rest.offset[i]
        if not np.allclose(delta, 0, atol=1e-7):
            slides[name] = np.broadcast_to(delta, (len(poses), 3)) + slides.get(name, 0)
    if any(pb[k].bone.use_connect for k in slides):
        raise ValueError("Joint glides need unconnected bones")
    previous = {}
    for f, q in enumerate(poses, start):
        for k, values in slides.items():
            bone = pb[k]
            basis = bone.bone if bone.bone.use_local_location else bone.parent.bone
            bone.location = basis.matrix_local.to_quaternion().inverted() @ Vector(
                values[f - start]
            )
            bone.keyframe_insert(data_path="location", frame=f)
        rotation = root.bone.matrix_local.to_quaternion()
        root.location = (
            rotation.inverted() @ Vector(q[0])
            if root.bone.use_local_location
            else Vector(q[0])
        )
        root.keyframe_insert(data_path="location", frame=f)
        for k, v in zip(body.names, q[1:]):
            quat = Quaternion(Vector(v)) if v.any() else Quaternion()
            if k in previous and quat.dot(previous[k]) < 0:
                quat.negate()
            previous[k] = quat
            pose_delta(rig, k, quat, f)
    _linear(rig.animation_data.action)


def rest_points(obj):
    p = np.empty((len(obj.data.vertices), 3), "f")
    obj.data.vertices.foreach_get("co", p.ravel())
    m = np.asarray(obj.matrix_world)
    return p @ m[:3, :3].T + m[:3, 3]


def _check_layer(obj, rig):
    if (
        obj.type != "MESH"
        or any(m.type == "ARMATURE" for m in obj.modifiers)
        or obj.find_armature() is not None
    ):
        raise ValueError("Expected unbound mesh")
    if any(g.name in rig.data.bones for g in obj.vertex_groups):
        raise ValueError("Existing skin groups")


class Skin:
    """Reusable nearest triangle weight transfer in world space. Build before posing."""

    def __init__(self, source, rig, bones=None):
        from mathutils.bvhtree import BVHTree
        from mathutils import Vector

        self.rig = rig
        mesh = source.data
        mesh.calc_loop_triangles()
        self.names = {
            g.index: g.name
            for g in source.vertex_groups
            if g.name in rig.data.bones and (bones is None or g.name in bones)
        }
        self.groups = [
            {
                g.group: g.weight
                for g in v.groups
                if g.group in self.names and g.weight > 0
            }
            for v in mesh.vertices
        ]
        self.p = [Vector(v) for v in rest_points(source)]
        self.tris = [
            tuple(t.vertices)
            for t in mesh.loop_triangles
            if all(self.groups[i] for i in t.vertices) and t.area > 1e-12
        ]
        if not self.tris:
            raise ValueError("No weighted triangles")
        self.tree = BVHTree.FromPolygons(self.p, self.tris, all_triangles=True)

    def weights(self, obj, *, reach):
        from mathutils import Vector, geometry

        _check_layer(obj, self.rig)
        if not np.isfinite(reach) or reach <= 0:
            raise ValueError("Invalid reach")
        p = rest_points(obj)
        weights = {}
        distances = []
        for i, v in enumerate(p):
            hit, _, idx, dist = self.tree.find_nearest(Vector(v), reach)
            if hit is None:
                raise ValueError(f"{obj.name}: out of range at vertex {i}")
            distances.append(dist)
            ids = self.tris[idx]
            bary = geometry.barycentric_transform(
                hit,
                *(self.p[k] for k in ids),
                Vector((1, 0, 0)),
                Vector((0, 1, 0)),
                Vector((0, 0, 1)),
            )
            for j, factor in zip(ids, bary):
                group = self.groups[j]
                scale = max(0.0, factor) / sum(group.values())
                for group_id, w in group.items():
                    name = self.names[group_id]
                    if name not in weights:
                        weights[name] = np.zeros(len(p))
                    weights[name][i] += scale * w
        return weights, np.array(distances)

    def transfer(self, obj, *, reach):
        weights, distances = self.weights(obj, reach=reach)
        bind(obj, self.rig, weights)
        return distances


def append_portrait(path, collection):
    """Append just the native face rig and renderable parts from a portrait library."""
    import bpy

    key = "AnimWeaver Portrait"
    legacy = None
    with bpy.data.libraries.load(str(path), link=False) as (src, dst):
        if key in src.collections:
            dst.collections = [key]
            # Older reference grooms lived outside the reusable portrait collection.
            if "Reference groom" in src.collections:
                dst.collections = [key, "Reference groom"]
        elif "Portrait rig" in src.objects:
            # Earlier exports stored the rig beside the preview studio.
            legacy = list(src.objects)
            dst.objects = legacy.copy()
        else:
            raise ValueError(
                "No portrait collection. Mount the existing armature root directly."
            )
    if legacy:
        from .portrait_run.native_rig import portrait_collection

        root = dst.objects[legacy.index("Portrait rig")]
        group = portrait_collection(root)
        for obj in dst.objects:
            if obj and obj.users == 0:
                bpy.data.objects.remove(obj)
    else:
        group = dst.collections[0]
    group.use_fake_user = False
    roots = [obj for obj in group.objects if obj.type == "ARMATURE" and not obj.parent]
    if len(roots) != 1:
        raise ValueError("Expected one portrait armature")
    if not legacy and len(dst.collections)>1:
        for obj in dst.collections[1].objects:
            if (obj.type=="CURVES" and not obj.hide_render and obj.parent==roots[0]
                    and obj.name not in group.objects):
                group.objects.link(obj)
    collection.children.link(group)
    bpy.context.view_layer.update()
    return roots[0]


def assemble(rig, body, *, mounts=None, skins=None, solved=None):
    """Assemble in the fitting pose. Return role -> visible geometry for delivery.

    mounts maps role to (unparented root, bone) or (root, bone, world fit delta).
    skins maps role to (unbound mesh, maximum transfer distance).
    solved maps role to an independently animated object. It gets no extra parent.
    """
    import bpy
    from mathutils import Matrix

    bpy.context.view_layer.update()
    parts = {}
    seen = {rig}
    pending = []

    def collect(role, root):
        if not isinstance(role, str) or not role.strip():
            raise ValueError("Expected a nonempty part name")
        for obj in (root, *root.children_recursive):
            if obj in seen:
                raise ValueError(f"Repeated assembly object {obj.name}")
            seen.add(obj)
            if obj.type not in {"MESH", "CURVE", "CURVES"} or obj.hide_render:
                continue
            if obj.users_collection and all(
                c.hide_render for c in obj.users_collection
            ):
                continue
            part = obj.get("aw_part", "groom" if obj.type == "CURVES" else role)
            parts.setdefault(part, []).append(obj)

    collect("body", body)
    for role, values in (mounts or {}).items():
        root, bone, *fit = values
        if root.parent or bone not in rig.pose.bones or len(fit) > 1:
            raise ValueError("Mount a free root on an existing bone")
        mat = Matrix(fit[0]) if fit else Matrix.Identity(4)
        if (
            np.shape(mat) != (4, 4)
            or not np.isfinite(mat).all()
            or not np.allclose(mat[3], [0, 0, 0, 1])
            or abs(mat.determinant()) < 1e-12
        ):
            raise ValueError("Invalid mount transform")
        collect(role, root)
        pending.append((root, bone, mat))
    for role, obj in (solved or {}).items():
        collect(role, obj)
    # Resolve all surface queries before mutating the rig or any garment.
    transfers = []
    if skins:
        source = Skin(body, rig)
        for role, (obj, reach) in skins.items():
            collect(role, obj)
            weights, _ = source.weights(obj, reach=reach)
            transfers.append((obj, weights))
    for obj, weights in transfers:
        bind(obj, rig, weights)
    for root, bone, mat in pending:
        # The socket owns the offset. Existing root animation, local jaw and
        # eye bones and driven shape keys retain their authored local axes.
        socket = bpy.data.objects.new(root.name + " socket", None)
        bpy.context.scene.collection.objects.link(socket)
        socket.matrix_world = mat
        attach(socket, rig, bone)
        root.parent = socket
        root.parent_type = "OBJECT"
        root.matrix_parent_inverse = Matrix.Identity(4)
    for role, members in parts.items():
        for obj in members:
            obj["aw_part"] = role
    bpy.context.view_layer.update()
    return parts


def bind_section(obj, rig, bones, stations, axis=(0, 0, 1)):
    """Continuous skin across landmarks on a world axis. Constant outside end stations."""
    from .soft_motion import section_blend

    _check_layer(obj, rig)
    t = np.asarray(stations, float)
    a = np.asarray(axis, float)
    if (
        t.shape != (len(bones),)
        or len(t) < 2
        or len(set(bones)) != len(t)
        or a.shape != (3,)
        or not np.isfinite(a).all()
        or np.linalg.norm(a) < 1e-9
    ):
        raise ValueError("Invalid section stations")
    h = rest_points(obj) @ (a / np.linalg.norm(a))
    ix, v = section_blend(h, t)
    weights = np.zeros((len(h), len(t)))
    rows = np.arange(len(h))
    weights[rows, ix] = 1 - v
    weights[rows, ix + 1] = v
    return bind(obj, rig, dict(zip(bones, weights.T)))


def guides(obj, frames, *, indices=None):
    """Sample evaluated world coordinates without changing the caller's frame."""
    import bpy

    scene = bpy.context.scene
    old = scene.frame_current, scene.frame_subframe
    samples = []
    try:
        for f in frames:
            scene.frame_set(f)
            ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
            if len(ev.data.vertices) != len(obj.data.vertices):
                raise ValueError("Changing guide topology")
            world = rest_points(ev)
            samples.append(world if indices is None else world[indices])
    finally:
        scene.frame_set(old[0], subframe=old[1])
    return np.stack(samples)


def contact_drift(samples, normal=(0, 0, 1)):
    """Per-frame peak sliding and lift of world contacts relative to first sample."""
    xyz = np.asarray(samples, float)
    axis = np.asarray(normal, float)
    if (
        xyz.ndim != 3
        or xyz.shape[2] != 3
        or not xyz.size
        or not np.isfinite(xyz).all()
        or axis.shape != (3,)
        or not np.isfinite(axis).all()
        or np.linalg.norm(axis) < 1e-9
    ):
        raise ValueError("Expected nonempty TxNx3 samples and a support normal")
    axis = axis / np.linalg.norm(axis)
    delta = xyz - xyz[0]
    height = delta @ axis
    slide = delta - height[..., None] * axis
    return dict(
        slide=np.linalg.norm(slide, axis=-1).max(axis=1).tolist(),
        lift=np.maximum(0, height.max(axis=1)).tolist(),
        sink=np.maximum(0, -height.min(axis=1)).tolist(),
        travel=np.linalg.norm(delta, axis=-1).max(axis=1).tolist(),
    )
