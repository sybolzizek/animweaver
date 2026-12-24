"""Assemble separately editable surface patches with shared border normals."""

import numpy as np


def patches(p, f, uv, labels, names=None):
    import bpy

    if len(f) != len(labels) or uv.shape != (len(f), 3, 2):
        raise ValueError("unregistered charts")
    normals = np.zeros_like(p, dtype=float)
    a, b, c = p[f].transpose(1, 0, 2)
    np.add.at(normals, f.ravel(), np.cross(b - a, c - a).repeat(3, axis=0))
    normals /= np.maximum(1e-10, np.linalg.norm(normals, axis=1, keepdims=True))
    objects = []
    for key in np.unique(labels):
        take = labels == key
        ids, rev = np.unique(f[take], return_inverse=True)
        name = (names or {}).get(int(key), f"Patch {key}")
        me = bpy.data.meshes.new(name)
        me.from_pydata(p[ids].tolist(), [], rev.reshape(-1, 3).tolist())
        me.update()
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        me.normals_split_custom_set_from_vertices(normals[ids].tolist())
        me.uv_layers.new(name="Surface").data.foreach_set(
            "uv", uv[take].astype("f").ravel()
        )
        obj = bpy.data.objects.new(name, me)
        obj["region"] = int(key)
        bpy.context.collection.objects.link(obj)
        objects.append(obj)
    return objects


def bind_rules(objects, rules, material):
    """Apply optical priors to mapped surfaces without changing the shared atlas."""
    for obj in objects:
        rule = rules[obj["region"]]
        thickness = rule.get("thickness", 0)
        if thickness:
            if thickness < 0:
                raise ValueError("expected positive inward thickness")
            shell = obj.modifiers.new("Inward shell", "SOLIDIFY")
            shell.thickness = thickness
            shell.offset = -1
        mat = material.copy()
        mat.name = rule["name"]
        t = mat.node_tree
        shader = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")
        for key, socket in [("roughness", "Roughness"), ("metal", "Metallic")]:
            if key not in rule:
                continue
            value = rule[key]
            blend = rule.get("prior", 0.74)
            if not 0 <= value <= 1 or not 0 <= blend <= 1:
                raise ValueError("expected normalized material values")
            pin = shader.inputs[socket]
            if not pin.is_linked:
                pin.default_value = value
                continue
            mix = t.nodes.new("ShaderNodeMixRGB")
            mix.location = (-310, 260 if key == "metal" else 0)
            mix.inputs[0].default_value = blend
            t.links.new(pin.links[0].from_socket, mix.inputs[1])
            mix.inputs[2].default_value = (value, value, value, 1)
            t.links.new(mix.outputs[0], pin)
        obj.data.materials.append(mat)


def spawn(name, p, f, uv, radius):
    from .asset_structure import solid

    obj = solid(name, p.tolist(), f.tolist(), radius=radius)
    me = obj.data
    indices = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", indices)
    me.uv_layers.new(name="Projection").data.foreach_set(
        "uv", uv[indices].astype("f").ravel()
    )
    return obj


def axial(name, fit, material, *, inner=0.01, outer=1, back=-1, front=0, bevel=0.02):
    """Emit a fitted annulus or polygon with a radial bevel and measured axis."""
    from mathutils import Matrix
    from .asset_structure import turn

    r = fit["radius"]
    a, b = inner * r, outer * r
    z, w = back * fit["depth"], front * fit["depth"]
    if not 0 < a < b or not z < w or bevel < 0:
        raise ValueError("invalid section")
    h = min(r * bevel, (b - a) * 0.35, (w - z) * 0.35)
    section = (
        [(a, z), (b, z), (b, w - h), (b - h, w), (a + h, w), (a, w - h)]
        if h
        else [(a, z), (b, z), (b, w), (a, w)]
    )
    o = turn(
        name,
        section,
        material,
        start=fit["phase"],
        segments=fit["sides"] or 96,
        radius=h * 0.32,
    )
    o.rotation_euler = Matrix(fit["basis"]).transposed().to_euler()
    o.location = fit["origin"]
    return o


def conduit(name, line, material, *, radius, pitch=None):
    from .freeform import sweep
    from .asset_structure import solid

    if radius <= 0 or (pitch is not None and pitch <= 0):
        raise ValueError("invalid profile")
    size = radius
    if pitch:
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        size = radius * (
            1.08 - 0.105 * (0.5 + 0.5 * np.cos(2 * np.pi * arc / pitch)) ** 3
        )
    a = np.arange(24) * np.pi / 12
    p, f = sweep(line, size, size, section=np.c_[np.cos(a), np.sin(a)])
    return solid(name, p.tolist(), f, material)


def weld_carrier(objects, tolerance=1e-6):
    """Rejoin the patch atlas before Boolean work, keeping per-loop UVs."""
    import bpy
    import bmesh

    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    target = objects[0]
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.join()
    bm = bmesh.new()
    bm.from_mesh(target.data)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=tolerance)
    bm.to_mesh(target.data)
    bm.free()
    target.data.update()
    return target


def subtract(target, tool, *, lining=None, self_intersection=False):
    from .asset_structure import cut
    from mathutils import Matrix
    import bpy
    import bmesh

    original = target.data
    target.data = original.copy()

    def audit(mesh):
        bm = bmesh.new()
        bm.from_mesh(mesh)
        result = (
            len(bm.faces),
            sum(not e.is_manifold for e in bm.edges),
            bm.calc_volume(),
        )
        bm.free()
        return result

    before = audit(original)
    try:
        bpy.context.view_layer.update()
        solvers = ["EXACT"]
        if (
            before[1] == 0
            and "MANIFOLD"
            in bpy.types.BooleanModifier.bl_rna.properties["solver"].enum_items.keys()
        ):
            solvers.append("MANIFOLD")
        for solver in solvers:
            if solver != "EXACT":
                failed = target.data
                target.data = original.copy()
                bpy.data.meshes.remove(failed)
            cut(
                target,
                tool,
                [Matrix.Identity(4)],
                self_intersection=self_intersection,
                solver=solver,
            )
            after = audit(target.data)
            if after[1] <= before[1] and before[2] * 0.65 < after[2] < before[2] - 1e-8:
                break
        else:
            raise ValueError(f"rejected solid cut: {before} -> {after}")
        if lining:
            from mathutils.bvhtree import BVHTree

            mesh = tool.data
            tree = BVHTree.FromPolygons(
                [tool.matrix_basis @ v.co for v in mesh.vertices],
                [list(f.vertices) for f in mesh.polygons],
            )
            target.data.materials.append(lining)
            for face in target.data.polygons:
                if tree.find_nearest(face.center)[3] < 1e-5:
                    face.material_index = len(target.data.materials) - 1
                    face.use_smooth = False
        if original.users == 0:
            bpy.data.meshes.remove(original)
        return dict(before=before, after=after, solver=solver)
    except Exception:
        failed = target.data
        target.data = original
        bpy.data.meshes.remove(failed)
        raise
    finally:
        bpy.data.objects.remove(tool, do_unlink=True)


def socket_cut(target, spec, lining, *, clearance=0.025):
    from .freeform import loft
    from .asset_structure import solid

    theta = spec["phase"] + np.arange(spec["sides"] or 64) * 2 * np.pi / (
        spec["sides"] or 64
    )
    r = spec["radius"] * (1 + clearance)
    z = spec["depth"]
    rings = np.array(
        [
            np.c_[
                r * k * np.cos(theta), r * k * np.sin(theta), np.full(len(theta), h * z)
            ]
            for k, h in [(1, -0.77), (1, -0.03), (1.14, 0.17), (1.14, 2)]
        ]
    )
    points, faces = loft(rings, cap=True)
    tool = solid(
        "Seat cutter", (points @ spec["basis"] + spec["origin"]).tolist(), faces
    )
    return subtract(target, tool, lining=lining)


def install_panel(obj, mesh, edge_material):
    """Replace a relief and its modifiers with one chart and analytic normals."""
    import bpy

    me = bpy.data.meshes.new(obj.name + " continuous")
    me.from_pydata(mesh["p"].tolist(), [], mesh["f"].tolist())
    me.update()
    me.materials.append(obj.data.materials[0])
    me.materials.append(edge_material)
    me.polygons.foreach_set("material_index", mesh["material"].astype("int32"))
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    me.uv_layers.new(name="Projection").data.foreach_set(
        "uv", mesh["uv"][mesh["f"]].astype("f").ravel()
    )
    me.normals_split_custom_set_from_vertices(mesh["normals"].tolist())
    obj.modifiers.clear()
    obj.data = me
