"""Freeze evaluated meshes and curves in an animated attachment's local frame."""

import numpy as np


def snapshot(root, objects, collection):
    """Preserve evaluated UVs and materials. Select rigid pieces explicitly."""
    import bpy

    deps = bpy.context.evaluated_depsgraph_get()
    inverse = root.evaluated_get(deps).matrix_world.inverted()
    output = []
    for src in objects:
        if src.hide_render or src.type not in {"MESH", "CURVE", "SURFACE"}:
            continue
        ev = src.evaluated_get(deps)
        mesh = bpy.data.meshes.new_from_object(
            ev, preserve_all_data_layers=True, depsgraph=deps
        )
        if not mesh.polygons:
            bpy.data.meshes.remove(mesh)
            continue
        transform = inverse @ ev.matrix_world
        mesh.transform(transform)
        if transform.to_3x3().determinant() < 0:
            mesh.flip_normals()
        mesh.update()
        for i, slot in enumerate(src.material_slots):
            if slot.material and i < len(mesh.materials):
                mesh.materials[i] = slot.material
        ob = bpy.data.objects.new(src.name + " | frozen", mesh)
        collection.objects.link(ob)
        output.append(ob)
    if not output:
        raise ValueError("Empty rigid snapshot")
    return output


def bounds(objects):
    """Bounds of captured geometry in shared local coordinates."""
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for ob in objects:
        v = np.empty((len(ob.data.vertices), 3), "f")
        ob.data.vertices.foreach_get("co", v.ravel())
        low = np.minimum(low, v.min(0))
        high = np.maximum(high, v.max(0))
    if not np.isfinite([low, high]).all():
        raise ValueError("Invalid geometry")
    return low, high
