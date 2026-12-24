"""Attach hard parts and normalized soft skins in an armature's rest pose."""

import numpy as np


def attach(obj, rig, bone):
    from mathutils import Matrix

    if bone not in rig.pose.bones:
        raise ValueError(bone)
    world = obj.matrix_world.copy()
    obj.parent = rig
    obj.parent_type = "BONE"
    obj.parent_bone = bone
    obj.matrix_parent_inverse = (
        rig.matrix_world
        @ rig.pose.bones[bone].matrix
        @ Matrix.Translation((0, rig.data.bones[bone].length, 0))
    ).inverted()
    obj.matrix_basis = world


def bind(obj, rig, weights):
    """Use one scalar array per bone. Reserve existing vertex groups."""
    n = len(obj.data.vertices)
    a = np.stack(list(weights.values())).astype(float)
    if (
        a.shape != (len(weights), n)
        or not np.isfinite(a).all()
        or (a < 0).any()
        or (a.sum(0) <= 0).any()
    ):
        raise ValueError("invalid skin weights")
    for name in weights:
        if name not in rig.data.bones or name in obj.vertex_groups:
            raise ValueError(name)
    a /= a.sum(0)
    for name, row in zip(weights, a):
        g = obj.vertex_groups.new(name=name)
        for i in np.flatnonzero(row):
            g.add([int(i)], float(row[i]), "REPLACE")
    mod = obj.modifiers.new("Costume skin", "ARMATURE")
    mod.object = rig
    mod.use_deform_preserve_volume = True
    obj.modifiers.move(len(obj.modifiers) - 1, 0)
    return mod


def garment_contacts(garment, accept):
    """Return intersecting triangle counts per evaluated collection instance.
    accept receives instance parent and evaluated object. Surface contacts only.
    """
    import bpy
    from mathutils.bvhtree import BVHTree

    deps = bpy.context.evaluated_depsgraph_get()

    def tree(ob, matrix):
        data = ob.data
        data.calc_loop_triangles()
        return BVHTree.FromPolygons(
            [matrix @ v.co for v in data.vertices],
            [tuple(t.vertices) for t in data.loop_triangles],
            all_triangles=True,
        )

    robe = garment.evaluated_get(deps)
    target = tree(robe, robe.matrix_world)
    hits = []
    for ins in deps.object_instances:
        if (
            ins.is_instance
            and ins.parent
            and ins.object.type == "MESH"
            and accept(ins.parent, ins.object)
        ):
            pairs = tree(ins.object, ins.matrix_world).overlap(target)
            hits.append((ins.parent.name, ins.object.name, len(pairs)))
    return hits


def character_root(rig, scale=1.0):
    """Group an unparented rest-scale rig and its loose skins under one transform."""
    import bpy

    if rig.type != "ARMATURE" or rig.parent or not np.allclose(rig.scale, 1):
        raise ValueError("Expected an unparented armature at bind scale one")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a positive finite uniform scale")
    scene = bpy.context.scene
    skins = [
        obj for obj in scene.objects if obj.parent is None
        and any(m.type == "ARMATURE" and m.object == rig for m in obj.modifiers)
    ]
    root = bpy.data.objects.new(rig.name + " | Assembly", None)
    scene.collection.objects.link(root)
    for obj in [rig, *skins]:
        obj.parent = root
    root.scale = (float(scale),) * 3
    bpy.context.view_layer.update()
    return root


def seam_gap(source, target, stride=1):
    """Nearest evaluated surface distances in world units for a trim or cuff."""
    import bpy
    from mathutils.bvhtree import BVHTree

    deps = bpy.context.evaluated_depsgraph_get()
    ob = target.evaluated_get(deps)
    tree = BVHTree.FromPolygons(
        [ob.matrix_world @ v.co for v in ob.data.vertices],
        [tuple(p.vertices) for p in ob.data.polygons],
    )
    trim = source.evaluated_get(deps)
    distances = [tree.find_nearest(trim.matrix_world @ v.co)[3]
                 for v in list(trim.data.vertices)[::stride]]
    return np.percentile(distances, [50, 95, 100]).tolist()


def bind_posed(obj, rig, weights):
    """Bind a mesh tailored in the current pose using inverse linear skinning.

    Input points are in object space. Only use affine, non-envelope bones.
    """
    import bpy
    if obj.type != "MESH" or obj.data.shape_keys or not weights:
        raise ValueError("Expected a plain mesh and bone weights")
    bpy.context.view_layer.update()
    data = obj.data.vertices
    w = np.array(list(weights.values()), float)
    if w.shape != (len(weights), len(data)) or not np.isfinite(w).all() or (w < 0).any() or (w.sum(0) <= 0).any():
        raise ValueError("Invalid weights")
    matrix = obj.matrix_world.inverted() @ rig.matrix_world
    inv = matrix.inverted()
    transforms = []
    for key in weights:
        pb = rig.pose.bones[key]
        if not pb.bone.use_deform or pb.bone.bbone_segments != 1:
            raise ValueError(key)
        transforms.append(np.array(matrix @ pb.matrix @ pb.bone.matrix_local.inverted() @ inv)[:3])
    blend = np.einsum('bn,bij->nij', w / w.sum(0), transforms)
    if np.any(np.linalg.cond(blend[:, :, :3]) > 100):
        raise ValueError("Near singular pose blend")
    xyz = np.empty(len(data)*3, 'f')
    data.foreach_get('co', xyz)
    rest = np.linalg.solve(blend[:, :, :3], (xyz.reshape(-1, 3)-blend[:, :, 3])[..., None])
    mod = bind(obj, rig, weights)
    mod.use_deform_preserve_volume = False
    data.foreach_set('co', np.ascontiguousarray(rest, 'f').ravel())
    obj.data.update()
    return mod
