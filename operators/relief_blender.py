"""Blender bindings for registered reliefs, openwork, textured profiles and set extensions."""

from pathlib import Path
import numpy as np
import bpy
from mathutils import Matrix, Vector
from .asset_look import mapped
from .pocket_prop import finish


def triangles(name, p, f, uv, material, *, smooth=True):
    """One indexed mesh with point or loop UV. Intended for linked instances."""
    p = np.ascontiguousarray(p, "f")
    f = np.ascontiguousarray(f, "i")
    uv = np.asarray(uv)
    if (
        p.shape != (len(p), 3)
        or f.shape != (len(f), 3)
        or not len(f)
        or f.min() < 0
        or f.max() >= len(p)
    ):
        raise ValueError("invalid indexed geometry")
    if uv.shape == (len(p), 2):
        uv = uv[f]
    if (
        uv.shape != (*f.shape, 2)
        or not np.isfinite(p).all()
        or not np.isfinite(uv).all()
    ):
        raise ValueError("invalid coordinates")
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(p))
    me.vertices.foreach_set("co", p.ravel())
    me.loops.add(f.size)
    me.loops.foreach_set("vertex_index", f.ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set("loop_start", np.arange(0, f.size, 3, dtype="i"))
    me.update(calc_edges=True)
    me.uv_layers.new(name="Surface").data.foreach_set(
        "uv", np.ascontiguousarray(uv, "f").ravel()
    )
    me.polygons.foreach_set("use_smooth", np.full(len(f), smooth, bool))
    me.materials.append(material)
    return me


def place(
    col, data, location, normal=(0, 0, 1), up=(0, 1, 0), scale=(1, 1, 1), *, name=None
):
    """Frame a surface with +Z pointing out, +Y projected onto the tangent plane."""
    z = Vector(normal).normalized()
    x = Vector(up).cross(z).normalized()
    if not x.length:
        raise ValueError("invalid placement frame")
    mat = Matrix((x, z.cross(x), z)).transposed().to_4x4()
    mat.translation = Vector(location)
    obj = bpy.data.objects.new(name or data.name, data)
    col.objects.link(obj)
    obj.matrix_world = mat @ Matrix.Diagonal((*scale, 1))
    return obj


def packed(node, file, data=False):
    im = bpy.data.images.load(str(Path(file).resolve()), check_existing=True)
    if data:
        im.colorspace_settings.name = "Non-Color"
    if not im.packed_file:
        im.pack()
    node.image = im
    return node


def vertical_camera(cam, parameters, *, sensor=36.0):
    """Apply reference_relief.frame_vertical parameters to an unparented camera."""
    if (
        cam.type != "CAMERA"
        or cam.parent
        or len(parameters) != 6
        or not np.isfinite(parameters).all()
    ):
        raise ValueError("expected a free camera and six fitted parameters")
    x, y, z, yaw, lens, shift = parameters
    if sensor <= 0 or lens <= 0:
        raise ValueError("invalid focal length or sensor")
    cam.data.type = "PERSP"
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = sensor
    cam.data.lens = lens
    cam.data.shift_x = 0
    cam.data.shift_y = shift
    cam.matrix_world = (
        Matrix.Translation((x, y, z))
        @ Matrix.Rotation(yaw - np.pi / 2, 4, "Z")
        @ Matrix.Rotation(np.pi / 2, 4, "X")
    )
    return cam


def mount_point(cam, scene, uv, point, normal):
    """Intersect a top-left normalized reference observation with a mounting plane."""
    if cam.data.type != "PERSP" or not np.isfinite(uv).all() or len(uv) != 2:
        raise ValueError("expected perspective film coordinates")
    frame = np.array(cam.data.view_frame(scene=scene))
    low, high = frame.min(0), frame.max(0)
    local = low + (high - low) * [uv[0], 1 - uv[1], 0]
    ray = cam.matrix_world.to_quaternion() @ Vector(local)
    origin = cam.matrix_world.translation
    n = Vector(normal).normalized()
    if abs(ray.dot(n)) < 1e-8:
        raise ValueError("ray parallel to support")
    t = (Vector(point) - origin).dot(n) / ray.dot(n)
    if t <= 0:
        raise ValueError("support behind camera")
    return origin + ray * t


def panel(directory, *, base=0.7, coat=0.15, roughness=0.4, grain=0.8, back=False):
    """Bind color, roughness and tangent normals, with optional closure to a flat support."""
    directory = Path(directory)
    mat = finish(directory.name + " · observed", (base,) * 3, 0, roughness)
    mapped(
        mat,
        {k: directory / (k + ".png") for k in ("diff", "rough", "nor_gl")},
        pitch=1.0,
        uv=True,
        tint=1.0,
        grain=grain,
    )
    for node in mat.node_tree.nodes:
        if node.type == "TEX_IMAGE":
            if not node.image.packed_file:
                node.image.pack()
            node.extension = "EXTEND"
        if node.type == "BSDF_PRINCIPLED":
            node.inputs["Coat Weight"].default_value = coat
            node.inputs["Coat Roughness"].default_value = roughness * 0.61
    with np.load(directory / "surface.npz") as a:
        p, f, uv = a["p"], a["f"], a["uv"]
        if back:
            # Duplicate the boundary on the mounting plane and connect opposing walls.
            edges = np.c_[f.ravel(), np.roll(f, -1, axis=1).ravel()]
            _, inds, counts = np.unique(
                np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True
            )
            rim = edges[inds[counts == 1]]
            start, end = rim.T
            ids, index = np.unique(rim, return_inverse=True)
            low, high = index.reshape(-1, 2).T + len(p)
            center = len(p) + len(ids)
            walls = np.vstack(
                [
                    np.c_[end, start, low],
                    np.c_[end, low, high],
                    np.c_[high, low, np.full_like(low, center)],
                ]
            )
            bottom = np.vstack([p[ids], p.mean(axis=0)])
            bottom[:, 2] = min(p[:, 2].min(), 0.0) - 0.003
            p = np.vstack([p, bottom])
            uv = np.vstack([uv, uv[ids], [0.5, 0.5]])
            f = np.vstack([f, walls])
        me = triangles(directory.name, p, f, uv, mat)
        if back:
            me.polygons.foreach_set(
                "use_smooth", np.arange(len(f)) < len(f) - len(walls)
            )
        me["span"] = a["size"].tolist()
        me["relief"] = float(a["travel"])
    return me


def cutwork(name, file, material, *, width, height, depth, edge):
    """Extrude first, then bevel the welded solid to avoid unlimited curve miters."""
    import bmesh
    from .surface_finish import edge_finish

    if (
        not np.isfinite([width, height, depth, edge]).all()
        or min(width, height, depth) <= 0
        or not 0 <= edge < depth * 0.5
    ):
        raise ValueError("invalid openwork dimensions")
    with np.load(file) as archive:
        loops = list(archive.values())
    if not loops or any(
        p.ndim != 2
        or p.shape[1] != 2
        or len(p) < 3
        or not np.isfinite(p).all()
        or abs(p).max() > 0.5001
        for p in loops
    ):
        raise ValueError("expected normalized openwork loops")
    paths = bpy.data.curves.new(name, "CURVE")
    paths.dimensions = "2D"
    paths.fill_mode = "BOTH"
    paths.extrude = depth / 2
    paths.bevel_depth = 0
    paths.materials.append(material)
    for points in loops:
        s = paths.splines.new("POLY")
        s.points.add(len(points) - 1)
        s.use_cyclic_u = True
        s.points.foreach_set(
            "co",
            np.c_[
                points * [width, height],
                np.zeros(len(points)),
                np.ones(len(points)),
            ]
            .astype("f")
            .ravel(),
        )
    src = bpy.data.objects.new(name, paths)
    bpy.context.scene.collection.objects.link(src)
    obj = None
    try:
        dg = bpy.context.evaluated_depsgraph_get()
        raw = bpy.data.meshes.new_from_object(src.evaluated_get(dg))
        bm = bmesh.new()
        bm.from_mesh(raw)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=min(depth * 1e-3, 1e-5))
        bm.to_mesh(raw)
        bm.free()
        raw.update()
        obj = bpy.data.objects.new(name, raw)
        bpy.context.scene.collection.objects.link(obj)
        if edge:
            mod = edge_finish(obj, edge, segments=2, weighted=False)
            mod.use_clamp_overlap = True
        dg.update()
        result = bpy.data.meshes.new_from_object(obj.evaluated_get(dg))
        p = np.empty(len(result.vertices) * 3, "f")
        result.vertices.foreach_get("co", p)
        limit = np.array([width, height, depth]) * 0.5 + edge + 0.00001
        if (
            not len(p)
            or not len(result.polygons)
            or not np.isfinite(p).all()
            or np.any(np.abs(p.reshape(-1, 3)) > limit)
        ):
            bpy.data.meshes.remove(result)
            raise ValueError("openwork outside reference envelope")
        result.name = name
        return result
    finally:
        bpy.data.objects.remove(src, do_unlink=True)
        bpy.data.curves.remove(paths)
        if obj:
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.meshes.remove(raw)


def radial_field(depth, confidence, *, radius, span, parallax, travel):
    """Limit differential parallax for a camera moving within travel of the pole.

    A step in inverse distance across a skyline folds the UV projection when the
    viewer translates. Bound the angular shift per edge, retaining the depth in
    flat interiors. This is a continuous set extension, not disoccluded geometry.
    """
    z, c = np.asarray(depth, float), np.asarray(confidence, float)
    if (
        z.ndim != 2
        or min(z.shape) < 2
        or z.shape != c.shape
        or not np.isfinite([radius, span, parallax, travel]).all()
        or not 0 <= parallax < 0.9
        or not 0 < span < np.pi
        or radius <= 0
    ):
        raise ValueError("invalid depth or horizon bounds")
    good = np.isfinite(z) & (z > 0) & np.isfinite(c) & (c > 0.4)
    if not good.any() or travel < 0 or travel >= radius * (1 - parallax):
        raise ValueError("invalid observation or camera travel")
    lo, hi = np.percentile(z[good], [3, 90])
    w = np.where(good, np.clip((hi - z) / max(hi - lo, 1e-6), 0, 1), 0)
    inv = 1 / (radius * (1 - parallax * w))
    if travel > 0:
        delta = 0.26 * span / (z.shape[1] * travel)
        for axis in (0, 1):
            col = np.swapaxes(inv, 0, axis)
            for rows in (col, col[::-1]):
                for i in range(1, len(rows)):
                    rows[i] = np.minimum(rows[i], rows[i - 1] + delta)
    return 1 / inv


def horizon(
    file,
    fields,
    *,
    radius,
    azimuth,
    span,
    elevation,
    power=1.0,
    parallax=0.35,
    travel=0,
):
    """Radial relief for distant scenery only. Sky stays on the outer sphere."""
    if not 0 <= parallax < 0.9 or radius <= 0 or not 0 < span < np.pi:
        raise ValueError("invalid horizon bounds")
    with np.load(fields) as a:
        z, c = a["depth"][::2, ::2], a["confidence"][::2, ::2]
    u, v = np.meshgrid(np.linspace(0, 1, z.shape[1]), np.linspace(1, 0, z.shape[0]))
    phi = azimuth + span * (0.5 - u)
    theta = elevation + span * (v - 0.5) * z.shape[0] / z.shape[1]
    r = radial_field(z, c, radius=radius, span=span, parallax=parallax, travel=travel)
    p = (
        np.stack(
            [np.cos(phi) * np.cos(theta), np.sin(phi) * np.cos(theta), np.sin(theta)], 2
        )
        * r[:, :, None]
    )
    j = np.arange(r.size).reshape(r.shape)[:-1, :-1].ravel()
    w = z.shape[1]
    f = np.vstack([np.c_[j, j + w, j + 1], np.c_[j + 1, j + w, j + w + 1]])
    m = finish("Vista", (0.05,) * 3, 0, 1)
    tree = m.node_tree
    tx = packed(tree.nodes.new("ShaderNodeTexImage"), file)
    tx.extension = "EXTEND"
    tx.location = (-500, 180)
    em = tree.nodes.new("ShaderNodeEmission")
    em.inputs[1].default_value = power
    tree.links.new(tx.outputs[0], em.inputs[0])
    tree.links.new(em.outputs[0], tree.nodes.get("Material Output").inputs[0])
    m.cycles.emission_sampling = "NONE"
    return triangles(
        "Distant landscape", p.reshape(-1, 3), f, np.c_[u.ravel(), v.ravel()], m
    )


def stamp_sheets(data, roots, tips, widths, bow):
    """Conform cut foliage to existing stem-to-tip and fold frames."""
    p, f, uv = data["p"], data["f"], data["uv"]
    centers = np.asarray(roots)[:, None, :]
    length = np.asarray(tips)[:, None, :] - centers
    cross = np.asarray(widths)[:, None, :]
    u, v = p.T[:, :, None]
    pos = (
        centers
        + length * v
        + cross * u
        + np.asarray(bow)[:, None, :] * (4 * v * (1 - v) - 1.4 * abs(u))
    )
    faces = f[None] + len(p) * np.arange(len(roots))[:, None, None]
    return pos.reshape(-1, 3), faces.reshape(-1, 3), np.tile(uv, (len(roots), 1))
