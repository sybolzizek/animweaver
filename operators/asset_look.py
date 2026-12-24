"""Blender component registration, surface wear, mapped material and lighting."""

import numpy as np
from .surface_finish import softbox
from .surface_fields import snapshot, measure, publish
from .surface_transport import Surface


def seat(part, support, axis, *, gap=0, travel):
    """Translate a rigid component onto its named support along a world axis.
    Sample evaluated vertices against the first visible sheet of that support."""
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    if travel <= 0 or part == support or Vector(axis).length == 0:
        raise ValueError("invalid contact")
    direction = Vector(axis).normalized()
    dg = bpy.context.evaluated_depsgraph_get()
    src = part.evaluated_get(dg)
    dst = support.evaluated_get(dg)
    tree = BVHTree.FromPolygons(
        [dst.matrix_world @ v.co for v in dst.data.vertices],
        [p.vertices[:] for p in dst.data.polygons],
    )
    hits = []
    for v in src.data.vertices:
        pos = src.matrix_world @ v.co
        hit, n, _, _ = tree.ray_cast(pos + direction * travel, -direction)
        if hit is not None and n.dot(direction) > 0.05:
            hits.append((hit - pos).dot(direction) + gap)
    if not hits or abs(max(hits)) > travel:
        raise ValueError("no reachable seating surface")
    delta = max(hits)
    mat = part.matrix_world.copy()
    mat.translation += direction * delta
    part.matrix_world = mat
    return dict(samples=len(hits), offset=delta, support=support.name, part=part.name)


def weather(obj, *, scale, steps=3):
    if scale <= 0 or obj.modifiers:
        raise ValueError("resolve modifiers first")
    p, f = snapshot(obj)
    graph = Surface(p, f)
    seed = np.clip(measure(p, f)["ridge"] * scale, 0, 1)
    field = graph.diffuse(seed * graph.area, steps) / graph.area
    publish(obj, {"wear": np.clip(field, 0, 1)})


def mapped(mat, maps, *, pitch, wear=0, grain=0.15, tint=0.18, uv=False):
    """Map base color, roughness and tangent normals or box-projected relief."""
    import bpy

    if pitch <= 0 or (uv and "nor_gl" not in maps):
        raise ValueError("invalid texture mapping")
    t = mat.node_tree
    m = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")

    def node(kind, x, y):
        n = t.nodes.new("ShaderNode" + kind)
        n.location = x, y
        return n

    def wire(out, socket):
        if hasattr(out, "node"):
            t.links.new(out, socket)
        else:
            socket.default_value = out

    tex = node("TexCoord", -1700, 0)
    s = node("VectorMath", -1450, 0)
    s.operation = "SCALE"
    wire(tex.outputs["UV" if uv else "Object"], s.inputs[0])
    s.inputs["Scale"].default_value = 1 / pitch
    channels = {}
    for i, key in enumerate(["diff", "rough", "nor_gl"] if uv else ["diff", "rough"]):
        im = node("TexImage", -1200, 500 - i * 410)
        im.image = bpy.data.images.load(str(maps[key]), check_existing=True)
        if key != "diff":
            im.image.colorspace_settings.name = "Non-Color"
        if not uv:
            im.projection = "BOX"
            im.projection_blend = 0.32
        wire(s.outputs[0], im.inputs[0])
        channels[key] = im.outputs[0]

    def mix(a, b, f, x, y, op="MIX"):
        n = node("MixRGB", x, y)
        n.blend_type = op
        for i, v in enumerate((f, a, b)):
            wire(v, n.inputs[i])
        return n.outputs[0]

    attr = node("Attribute", -960, 830)
    attr.attribute_name = "aw_wear"
    mask = node("Math", -675, 790)
    mask.operation = "MULTIPLY"
    mask.use_clamp = True
    wire(attr.outputs["Fac"], mask.inputs[0])
    wire(wear, mask.inputs[1])
    exposed = mask.outputs[0]
    color = mix(
        m.inputs["Base Color"].default_value[:],
        channels["diff"],
        tint,
        -820,
        420,
        "MULTIPLY",
    )
    wire(mix(color, channels["diff"], exposed, -430, 510), m.inputs["Base Color"])
    for i, (k, target) in enumerate([("Roughness", 0.36), ("Metallic", 0.95)]):
        a = (m.inputs[k].default_value,) * 3 + (1,)
        if i == 0:
            a = mix(a, channels["rough"], 0.35, -820, 130)
        wire(mix(a, (target,) * 3 + (1,), exposed, -410, 240 - 230 * i), m.inputs[k])
    if uv:
        n = node("NormalMap", -520, -320)
        wire(channels["nor_gl"], n.inputs["Color"])
    else:
        n = node("Bump", -520, -320)
        wire(channels["rough"], n.inputs["Height"])
        n.inputs["Distance"].default_value = pitch * 0.001
    wire(grain, n.inputs["Strength"])
    wire(n.outputs[0], m.inputs["Normal"])
    return mat


def flag(position, target, size):
    """Black light blocker, hidden only from primary camera rays."""
    import bpy
    from mathutils import Vector

    bpy.ops.mesh.primitive_plane_add(size=1, location=position)
    obj = bpy.context.object
    obj.name = "Negative fill"
    obj.rotation_euler = (
        (Vector(target) - Vector(position)).to_track_quat("Z", "Y").to_euler()
    )
    obj.scale = (*size, 1)
    obj.visible_camera = False
    material = bpy.data.materials.new("Black velvet")
    material.use_nodes = True
    inputs = material.node_tree.nodes.get("Principled BSDF").inputs
    inputs["Base Color"].default_value = (0, 0, 0, 1)
    inputs["Specular IOR Level"].default_value = 0
    obj.data.materials.append(material)
    return obj


def studio(scene, hdr, *, power, lights, target, rotation=0):
    import bpy

    t = scene.world.node_tree
    env = t.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(hdr), check_existing=True)
    mapping = t.nodes.new("ShaderNodeMapping")
    mapping.inputs["Rotation"].default_value.z = rotation
    t.links.new(
        t.nodes.new("ShaderNodeTexCoord").outputs["Generated"], mapping.inputs[0]
    )
    t.links.new(mapping.outputs[0], env.inputs[0])
    bg = next(n for n in t.nodes if n.type == "BACKGROUND")
    t.links.new(env.outputs[0], bg.inputs[0])
    bg.inputs[1].default_value = power
    return [softbox(target=target, **item) for item in lights]
