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
