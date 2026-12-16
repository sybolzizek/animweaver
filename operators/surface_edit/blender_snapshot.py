"""Compare evaluated Blender positions on unchanged indexed topology, in object space."""

import numpy as np


def copy_static_camera(source, target):
    """Copy an unparented camera, including a not-yet-linked library object.

    matrix_world may still be the identity until a library object enters a
    dependency graph. Static transform channels are available via matrix_basis.
    """
    import bpy
    for obj in (source, target):
        if (obj.type != 'CAMERA' or obj.parent or obj.constraints
                or obj.animation_data or obj.data.animation_data):
            raise ValueError("expected unparented static cameras")
    if source == target or target.name not in bpy.context.view_layer.objects:
        raise ValueError("expected distinct cameras and a linked target")
    transform = source.matrix_basis.copy()
    target.data = source.data.copy()
    target.matrix_basis = transform
    bpy.context.view_layer.update()
    if not np.allclose(target.matrix_world, transform, atol=1e-6):
        raise ValueError("camera transform did not survive evaluation")


def snapshot(obj):
    import bpy

    bpy.context.view_layer.update()
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = ev.to_mesh()
    try:

        def read(seq, key, width, dtype):
            arr = np.empty(len(seq) * width, dtype)
            seq.foreach_get(key, arr)
            return arr.reshape(len(seq), width)

        return dict(
            positions=read(mesh.vertices, "co", 3, np.float32),
            corners=read(mesh.loops, "vertex_index", 1, np.int32).ravel(),
            sizes=read(mesh.polygons, "loop_total", 1, np.int32).ravel(),
        )
    finally:
        ev.to_mesh_clear()


def paired_patch(rest, posed, mask, *, owners=None):
    """Use a shared fan diagonal even if Blender changes its tessellation after posing."""
    if (
        not all(np.array_equal(rest[k], posed[k]) for k in ("corners", "sizes"))
        or rest["positions"].shape != posed["positions"].shape
    ):
        raise ValueError("Evaluated topology changed")
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape != (len(rest["positions"]),):
        raise ValueError("Need one boolean per vertex")
    sizes = rest["sizes"]
    corners = rest["corners"]
    offsets = np.cumsum(sizes) - sizes
    select = np.logical_and.reduceat(mask[corners], offsets)
    if not select.any():
        raise ValueError("Empty surface selection")
    triangles = []
    labels = []
    if owners is not None and np.shape(owners) != sizes.shape:
        raise ValueError("Expected one source id per evaluated polygon")
    for i in range(1, int(sizes[select].max()) - 1):
        take = select & (sizes > i + 1)
        idx = offsets[take]
        if owners is not None:
            labels.append(np.asarray(owners)[take])
        triangles.append(corners[idx[:, None] + [0, i, i + 1]])
    ids, inv = np.unique(np.vstack(triangles).ravel(), return_inverse=True)
    result = rest["positions"][ids], posed["positions"][ids], inv.reshape(-1, 3), ids
    return result if owners is None else (*result, np.concatenate(labels))


def face_owners(obj):
    """Propagate cage polygon IDs through native subdivision; remove temporary data."""
    import bpy

    mesh = obj.data
    if obj.mode != "OBJECT" or mesh.library or not len(mesh.polygons):
        raise ValueError("Expected local object-mode mesh with faces")
    tag = mesh.attributes.new("aw_probe_owner", "INT", "FACE")
    name = tag.name
    try:
        tag.data.foreach_set("value", np.arange(1, len(mesh.polygons) + 1, dtype="i"))
        mesh.update()
        bpy.context.view_layer.update()
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        attr = evaluated.attributes.get(name)
        if attr is None or attr.domain != "FACE" or attr.data_type != "INT":
            raise ValueError("Modifier stack discarded cage ownership")
        labels = np.empty(len(evaluated.polygons), "i")
        attr.data.foreach_get("value", labels)
        if np.any(labels < 1) or np.any(labels > len(mesh.polygons)):
            raise ValueError("Unmapped evaluated polygons")
        return labels - 1
    finally:
        mesh.attributes.remove(mesh.attributes[name])
        mesh.update()
        bpy.context.view_layer.update()


def exclusive_stages(obj, stages, *, selector="Stage", tolerance=1e-6):
    """Bind a single integer selector to absolute snapshots on a dedicated mesh.

    Stages include the basis in key order. Verify evaluated pre-modifier
    geometry for every selection. Do not use on a driven/animated asset.
    """
    import bpy

    data = obj.data.shape_keys
    if (
        not data
        or not data.use_relative
        or data.animation_data
        or selector in obj
        or list(stages) != list(data.key_blocks.keys())
        or len(stages) < 2
    ):
        raise ValueError("expected dedicated unanimated snapshot keys in order")
    keys = list(data.key_blocks)
    if any(k.relative_key != keys[0] or k.mute or k.vertex_group for k in keys[1:]):
        raise ValueError("expected unmasked snapshots relative to basis")
    obj[selector] = 0
    obj.id_properties_ui(selector).update(min=0, max=len(keys) - 1)
    path = '["' + bpy.utils.escape_identifier(selector) + '"]'
    for i, k in enumerate(keys[1:], 1):
        k.value = 0
        driver = k.driver_add("value").driver
        v = driver.variables.new()
        v.name = "stage"
        v.targets[0].id = obj
        v.targets[0].data_path = path
        driver.expression = f"stage == {i}"
    visibility = [m.show_viewport for m in obj.modifiers]
    try:
        for m in obj.modifiers:
            m.show_viewport = False
        errors = {}
        for i, (name, target) in enumerate(stages.items()):
            obj[selector] = i
            obj.update_tag()
            current = snapshot(obj)["positions"]
            if current.shape != np.shape(target) or not np.allclose(
                current, target, atol=tolerance, rtol=0
            ):
                raise ValueError("evaluated snapshot mismatch: " + name)
            errors[name] = float(np.max(np.abs(current - target)))
        return errors
    finally:
        for m, state in zip(obj.modifiers, visibility):
            m.show_viewport = state
        bpy.context.view_layer.update()
