"""Evaluate finger pad penetrations on a rigid shell, apply smooth rest-space corrections."""

import numpy as np


def seat_on_mesh(skin, prop, frame, groups, clearance=.00032, passes=6):
    """Seat opposing finger groups on a posed shell using its evaluated surfaces.

    Like clear_pads, the closing axis is local Y. Use on a closed single shell
    in metre units, with no other layers along that axis. Rays through apertures
    contribute no constraint. Use render subdivision for both contact meshes.
    """
    import bpy
    from mathutils.bvhtree import BVHTree

    scene = bpy.context.scene
    scene.frame_set(frame)
    graph = bpy.context.evaluated_depsgraph_get()
    mesh = prop.evaluated_get(graph).data
    tree = BVHTree.FromPolygons([v.co for v in mesh.vertices],
                                [p.vertices[:] for p in mesh.polygons])
    coords = np.array([v.co[:] for v in mesh.vertices])
    lo, hi = coords.min(0) - .001, coords.max(0) + .001

    def chart(x, z):
        valid = (lo[0] <= x) & (x <= hi[0]) & (lo[2] <= z) & (z <= hi[2])
        front = np.zeros_like(x)
        back = np.zeros_like(x)
        for i in np.flatnonzero(valid):
            near = tree.ray_cast((x[i], lo[1], z[i]), (0, 1, 0))[0]
            far = tree.ray_cast((x[i], hi[1], z[i]), (0, -1, 0))[0]
            if near is None or far is None:
                valid[i] = False
            else:
                front[i], back[i] = near.y, far.y
        return front, back, valid

    return clear_pads(skin, prop, frame, chart, groups, clearance, passes)


def clear_pads(skin, prop, frame, chart, groups, clearance=0.00045, passes=6):
    """chart(x,z) returns front depth, rear depth and inclusion mask in prop space.
    groups gives (bone prefixes, prop-local direction) pairs for opposing contacts.
    The common base must follow the prop rigidly. Validate all moving poses after baking.
    """
    import bpy
    from mathutils import Vector

    scene = bpy.context.scene
    scene.frame_set(frame)
    keys = [
        {g.index for g in skin.vertex_groups if g.name.startswith(prefix)}
        for prefix, _ in groups
    ]
    dirs = np.array([sign for _, sign in groups])
    if not np.all(abs(dirs) == 1):
        raise ValueError("Expected depth signs")

    def weights(me):
        a = np.zeros((len(me.vertices), len(keys)))
        table = {g: j for j, row in enumerate(keys) for g in row}
        for v in me.vertices:
            for item in v.groups:
                if item.group in table:
                    a[v.index, table[item.group]] += item.weight
        return a

    if skin.data.shape_keys:
        raise ValueError("Requires an independent rest mesh")
    rest = weights(skin.data)
    rw = rest.sum(1)
    rest /= np.maximum(1e-8, rw[:, None])
    rest *= np.clip(rw[:, None] * 2, 0, 1)
    arm = next(m.object for m in skin.modifiers if m.type == "ARMATURE")
    # Pull the offset back through each rest bone, normalized by skin weights.
    axis = prop.matrix_world.to_3x3().col[1].normalized()
    local = np.zeros((len(rest), 3))
    for group in skin.vertex_groups:
        bone = arm.pose.bones.get(group.name)
        if not bone or not any(group.index in k for k in keys):
            continue
        mat = (
            arm.matrix_world
            @ bone.matrix
            @ bone.bone.matrix_local.inverted()
            @ arm.matrix_world.inverted()
            @ skin.matrix_world
        )
        direction = np.array(mat.to_3x3().inverted() @ axis)
        for v in skin.data.vertices:
            for g in v.groups:
                if g.group == group.index:
                    local[v.index] += direction * g.weight
    local /= np.maximum(np.linalg.norm(local, axis=1, keepdims=True), 1e-8)
    history = []
    for _ in range(passes):
        bpy.context.view_layer.update()
        ev = skin.evaluated_get(bpy.context.evaluated_depsgraph_get())
        w = weights(ev.data)
        a = np.array(prop.matrix_world.inverted() @ ev.matrix_world)
        xyz = np.array([v.co[:] for v in ev.data.vertices]) @ a[:3, :3].T + a[:3, 3]
        x, y, z = xyz.T
        front, back, valid = chart(x, z)
        dist = (y[:, None] - np.where(dirs < 0, front[:, None], back[:, None])) * dirs
        push = np.maximum(
            0, np.where((w > 0.25) & valid[:, None], clearance - dist, 0).max(axis=0)
        )
        history.append(push.tolist())
        if push.max() < 1e-5:
            break
        delta = local * (rest @ (push * dirs))[:, None]
        for i in np.flatnonzero(rw):
            skin.data.vertices[int(i)].co += Vector(delta[i])
        skin.data.update()
    return history
