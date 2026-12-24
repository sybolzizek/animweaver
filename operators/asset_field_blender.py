"""Blender adapters for an RGB-derived multiscale carrier."""

import numpy as np
from .surface_fields import snapshot, publish


def cage(obj, materials, angle=0.86):
    import bpy
    import bmesh

    me = obj.data
    obj.modifiers.clear()
    if me.has_custom_normals:
        with bpy.context.temp_override(object=obj, active_object=obj):
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
    bm = bmesh.new()
    bm.from_mesh(me)
    sharp = bm.edges.layers.float.get("crease_edge") or bm.edges.layers.float.new(
        "crease_edge"
    )
    selected = {i for i, m in enumerate(me.materials) if m and m.name in materials}
    if not selected:
        raise ValueError("missing surface selection")
    weight = np.ones(len(bm.verts))
    for face in bm.faces:
        if face.material_index not in selected:
            for v in face.verts:
                weight[v.index] = 0
    for e in bm.edges:
        a, b = e.verts
        if (
            not e.is_manifold
            or e.calc_face_angle(0) > angle
            or min(weight[a.index], weight[b.index]) == 0
        ):
            e[sharp] = 1.0
            e.smooth = False
    pins = {v for e in bm.edges if e[sharp] > 0.5 for v in e.verts}
    for v in pins:
        weight[v.index] = 0
    for v in pins:
        for e in v.link_edges:
            j = e.other_vert(v).index
            weight[j] = min(0.4, weight[j])
    bm.to_mesh(me)
    bm.free()
    me.update()
    publish(obj, dict(mobility=weight))
    p, f = snapshot(obj)
    return dict(p=p, f=f, w=weight)


def refine(obj, points, levels=2):
    import bpy

    if not 1 <= levels <= 3:
        raise ValueError("invalid subdivision level")
    obj.data.vertices.foreach_set("co", points.astype("f").ravel())
    obj.data.update()
    sub = obj.modifiers.new("Continuous carrier", "SUBSURF")
    sub.levels = levels
    sub.render_levels = levels
    with bpy.context.temp_override(object=obj, active_object=obj):
        bpy.ops.object.modifier_apply(modifier=sub.name)
    me = obj.data
    w = np.empty(len(me.vertices), "f")
    me.attributes["aw_mobility"].data.foreach_get("value", w)
    p, f = snapshot(obj)
    return dict(p=p, f=f, w=np.clip(w, 0, 1))


def bind(obj, points, fields, materials, *, mix=0.7, polish=1):
    me = obj.data
    me.vertices.foreach_set("co", points.astype("f").ravel())
    me.update()
    publish(obj, fields)
    for mat in me.materials:
        if not mat or mat.name not in materials:
            continue
        t = mat.node_tree
        bs = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")
        link = t.links.new

        def attr(key, y):
            n = t.nodes.new("ShaderNodeAttribute")
            n.attribute_name = "aw_" + key
            n.location = (-1040, y)
            return n.outputs["Vector" if key == "pigment" else "Fac"]

        def multiply(a, b, y):
            n = t.nodes.new("ShaderNodeMath")
            n.operation = "MULTIPLY"
            n.location = (-810, y)
            link(a, n.inputs[0])
            n.inputs[1].default_value = b
            return n.outputs[0]

        alpha = multiply(attr("confidence", 850), mix, 850)
        for i, (name, value) in enumerate(
            [
                ("Base Color", attr("pigment", 640)),
                ("Roughness", multiply(attr("rough", 410), polish, 420)),
                ("Metallic", attr("wear", 180)),
            ]
        ):
            pin = bs.inputs[name]
            node = t.nodes.new("ShaderNodeMixRGB")
            node.location = (-240, 980 - i * 220)
            if pin.is_linked:
                link(pin.links[0].from_socket, node.inputs[1])
            else:
                val = pin.default_value
                node.inputs[1].default_value = val if i == 0 else (val, val, val, 1)
            link(alpha if i != 2 else value, node.inputs[0])
            if i == 2:
                node.inputs[2].default_value = (0.93, 0.93, 0.93, 1)
            else:
                link(value, node.inputs[2])
            link(node.outputs[0], pin)
        bs.inputs["Coat Weight"].default_value = 0.16
        bs.inputs["Coat Roughness"].default_value = 0.16
        if bs.inputs["Normal"].is_linked:
            bump = bs.inputs["Normal"].links[0].from_node
            if bump.type == "BUMP":
                link(multiply(attr("grain", -890), 0.32, -880), bump.inputs["Strength"])
