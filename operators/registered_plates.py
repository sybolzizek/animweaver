"""Extract load-bearing panels from material evidence in a registered surface chart.

Registration, cut and skinning all stay in the undeformed mesh. The output
remains editable. Work in metres for gauges and area, linear RGB for sampling.
"""

import bpy
import bmesh
import numpy as np
from .surface_patches import cut


def registered_rgb(obj, image, chart):
    """Bilinear per-corner sampling. Reject seams that require chart splitting."""
    me = obj.data
    n = len(me.vertices)
    tex = me.uv_layers[chart]
    uv = np.empty((len(me.loops), 2), "f")
    idx = np.empty(len(me.loops), "i")
    me.loops.foreach_get("vertex_index", idx)
    tex.data.foreach_get("uv", uv.ravel())
    p = np.zeros((n, 2))
    p[idx] = uv
    if np.any(abs(p[idx] - uv) > 1.0e-5):
        raise ValueError("Split UV seams before sampling a vertex field")
    w, h = image.size
    if min(w, h) < 2:
        raise ValueError("Missing registration image")
    rgb = np.empty((h, w, 4), "f")
    image.pixels.foreach_get(rgb.ravel())
    xy = (p * [w, h] - 0.5).clip(0, [w - 1, h - 1])
    i, j = xy.astype(int).T
    i1, j1 = np.minimum(i + 1, w - 1), np.minimum(j + 1, h - 1)
    x, y = (xy - np.column_stack((i, j))).T[:, :, None]
    out = (1 - y) * ((1 - x) * rgb[j, i] + x * rgb[j, i1]) + y * (
        (1 - x) * rgb[j1, i] + x * rgb[j1, i1]
    )
    return out[:, :3]


def _smooth(values, edges, passes, alpha=0.55):
    a = np.asarray(values, float).copy()
    i, j = np.r_[edges, edges[:, ::-1]].T
    neighbors = np.bincount(i, minlength=len(a))
    factor = np.divide(alpha, neighbors, out=np.zeros(len(a)), where=neighbors > 0)
    for _ in range(passes):
        d = np.zeros_like(a)
        np.add.at(d, i, a[j] - a[i])
        a += d * factor.reshape((-1,) + (1,) * (a.ndim - 1))
    return a


def fair_base(obj, *, passes=8, border_passes=16):
    """Reduce staircase edges and residual texture displacement before cutting."""
    if obj.data.users > 1:
        raise ValueError("Make the support mesh single user before fairing")
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.verts.index_update()
        edges = np.array([[v.index for v in e.verts] for e in bm.edges])
        rim = np.array([[v.index for v in e.verts] for e in bm.edges if e.is_boundary])
    finally:
        bm.free()
    # Apply the same linear smoothing to the basis and every corrective.
    # Never evaluate a posed mesh or throw away its rest coordinates.
    layers = [obj.data.vertices]
    if obj.data.shape_keys:
        layers.extend(k.data for k in obj.data.shape_keys.key_blocks)
    for layer in layers:
        coords = np.empty((len(layer), 3), "f")
        layer.foreach_get("co", coords.ravel())
        if len(rim):
            coords = _smooth(coords, rim, border_passes)
        coords = _smooth(coords, edges, passes, 0.42)
        layer.foreach_set("co", np.ascontiguousarray(coords, "f").ravel())
    obj.data.update()


def _follow_keys(ob, keys, offsets):
    """Let a support drive each relative corrective without an expression."""
    target = {}
    basis = np.array([v.co[:] for v in ob.data.vertices])
    for i, key in enumerate(keys):
        k = ob.shape_key_add(name=key.name, from_mix=False)
        target[key.name] = k
        if not i:
            continue
        pos = basis + offsets[:, (i - 1) * 3 : i * 3]
        k.data.foreach_set("co", np.ascontiguousarray(pos, "f").ravel())
        k.slider_min = key.slider_min
        k.slider_max = key.slider_max
        k.vertex_group = key.vertex_group
        k.mute = key.mute
        k.value = key.value
        drive = k.driver_add("value").driver
        drive.type = "SUM"
        var = drive.variables.new()
        var.type = "SINGLE_PROP"
        link = var.targets[0]
        link.id_type = "KEY"
        link.id = key.id_data
        link.data_path = key.path_from_id("value")
    for k in keys[1:]:
        target[k.name].relative_key = target[k.relative_key.name]


def _finish_patch(ob, base, weights, materials, thickness, bevel, scale):
    """Transfer original group names/weights and attach to existing armature."""
    for m in materials:
        ob.data.materials.append(m)
    for k, g in enumerate(base.vertex_groups):
        dest = ob.vertex_groups.new(name=g.name)
        for i in np.flatnonzero(weights[:, k] > 1.0e-7):
            dest.add([int(i)], float(weights[i, k]), "REPLACE")
    ob.data.polygons.foreach_set("use_smooth", np.ones(len(ob.data.polygons), bool))
    solid = ob.modifiers.new("Seated shell", "SOLIDIFY")
    solid.thickness = thickness / scale
    solid.offset = 0.70
    solid.material_offset_rim = 1 if len(materials) > 1 else 0
    if bevel:
        edge = ob.modifiers.new("Rolled perimeter", "BEVEL")
        edge.width = bevel / scale
        edge.segments = 3
        edge.limit_method = "ANGLE"
        edge.angle_limit = 1.04
        edge.use_clamp_overlap = True
        edge.harden_normals = True
    for mod in base.modifiers:
        if mod.type == "ARMATURE" and mod.object:
            step = ob.modifiers.new(mod.name, "ARMATURE")
            for name in (
                "object",
                "use_deform_preserve_volume",
                "use_vertex_groups",
                "use_bone_envelopes",
                "use_multi_modifier",
                "vertex_group",
                "invert_vertex_group",
            ):
                setattr(step, name, getattr(mod, name))
    ob.modifiers.new("Panel normals", "WEIGHTED_NORMAL").keep_sharp = True


def laminate(
    obj,
    field,
    name,
    materials,
    *,
    thickness=0.0022,
    bevel=0.00035,
    min_area=0.00007,
    smooth=3,
    rim_passes=10,
    collection=None,
):
    """Recover separate articulated islands from a signed *material* mask.
    The source should own only one weight/UV chart per vertex. No colour
    from the original image is needed to shade the manufactured parts.
    """
    if (
        not materials
        or thickness <= 0
        or not 0 <= bevel < thickness * 0.5
        or min_area < 0
    ):
        raise ValueError("Invalid materials or gauges")
    scales = np.array(obj.matrix_world.to_scale())
    if scales.min() <= 0 or np.ptp(scales) > scales.mean() * 0.0001:
        raise ValueError("Apply nonuniform scale first")
    scale = float(scales.mean())
    me = obj.data
    me.calc_loop_triangles()
    p = np.array([v.co[:] for v in me.vertices])
    f = np.array([t.vertices[:] for t in me.loop_triangles])
    e = np.array([e.vertices[:] for e in me.edges])
    w = np.zeros((len(p), len(obj.vertex_groups)))
    for v in me.vertices:
        for g in v.groups:
            w[v.index, g.group] = g.weight
    keys = []
    groups = w.shape[1]
    if me.shape_keys:
        if not me.shape_keys.use_relative:
            raise ValueError("Relative keys required for skin transfer")
        keys = list(me.shape_keys.key_blocks)
        for key in keys[1:]:
            delta = np.empty(p.shape, "f")
            key.data.foreach_get("co", delta.ravel())
            w = np.c_[w, delta - p]
    if np.shape(field) != (len(p),):
        raise ValueError("One material score per vertex")
    result = []
    parts = cut(p, f, _smooth(field, e, smooth))
    for part in parts:
        a, b, c = part.points[part.faces].transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() * 0.5 * scale**2
        if area < min_area or len(part.faces) < 8:
            continue
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(part.points, [], part.faces)
        # Isocuts frequently end within microns of an existing vertex.
        # Weld only these slivers and interpolate the original deformation field.
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            bm.verts.index_update()
            patch_weights = part.sample(w)
            origin = bm.verts.layers.int.new("source")
            for i, v in enumerate(bm.verts):
                v[origin] = i
            bmesh.ops.remove_doubles(
                bm, verts=list(bm.verts), dist=min(thickness * 0.081, 0.00018) / scale
            )
            bmesh.ops.delete(
                bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS"
            )
            if not bm.faces or any(len(e.link_faces) > 2 for e in bm.edges):
                bpy.data.meshes.remove(mesh)
                continue
            bm.verts.index_update()
            points = np.array([v.co[:] for v in bm.verts])
            weights = patch_weights[[v[origin] for v in bm.verts]]
            rim = np.array(
                [[v.index for v in e.verts] for e in bm.edges if e.is_boundary]
            )
            if len(rim):
                mix = _smooth(np.c_[points, weights], rim, rim_passes, 0.45)
                for v, q in zip(bm.verts, mix):
                    v.co = q[:3]
                weights = mix[:, 3:]
            bm.verts.layers.int.remove(origin)
            bm.normal_update()
            bm.to_mesh(mesh)
        finally:
            bm.free()
        mesh.update()
        ob = bpy.data.objects.new(name, mesh)
        (collection or obj.users_collection[0]).objects.link(ob)
        ob.parent = obj.parent
        ob.parent_type = obj.parent_type
        ob.parent_bone = obj.parent_bone
        ob.matrix_parent_inverse = obj.matrix_parent_inverse
        ob.matrix_basis = obj.matrix_basis
        ob["source_surface"] = obj.name
        ob["stock_area_mm2"] = round(area * 1e6, 3)
        _finish_patch(ob, obj, weights[:, :groups], materials, thickness, bevel, scale)
        if keys:
            _follow_keys(ob, keys, weights[:, groups:])
        result.append(ob)
    return result
