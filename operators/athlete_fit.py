"""Rest-fitted athletic build and material-space anatomy for an articulated MH actor."""

import numpy as np
from .arm_profile import radial_fields, _ease
from .portrait_relief import groove
from .wardrobe_balance import rest_change, taper
from .dressed_detail import array

ATTR = "aw_costal_chart"


def anatomy(x, z):
    """Smooth paired muscle bellies in lumbar units. Return height, creases and fascia."""
    u = np.sqrt(x * x + 0.0001)
    side = np.tanh(x * 14.0)

    def lobe(d, w):
        return np.exp(-((d / w) ** 2))

    def window(v, a, b, r):
        return _ease((v - a) / r) * _ease((b - v) / r)

    # Preserve the tendinous centre. Ends interlock with the lower costal margin.
    s = z + 0.27 * u + 0.31 * u * u - 0.016 * side
    band = window(z, -0.08, 0.886, 0.095)
    inner = groove(x, 0.006 * np.sin(z * 7), 0.035, 0.08) * band
    belly = np.zeros_like(z)
    cuts = np.zeros_like(z)
    for i, (at, width, weight) in enumerate(
        (
            (0.112, 0.131, 0.48),
            (0.351, 0.117, 0.85),
            (0.557, 0.114, 1.0),
            (0.763, 0.108, 0.94),
        )
    ):
        a = s + side * (0.009 * (-1) ** i)
        belly += (
            weight
            * lobe(a - at, width)
            * lobe(u - (0.106 + at * 0.057), 0.129)
        )
        if i:
            cuts += lobe(a - at + width * 0.84, 0.029) * lobe(u - 0.14, 0.115)
    flank = groove(u, 0.252 + 0.078 * z, 0.033, 0.1) * band
    oblique = lobe(u - 0.345 - 0.112 * z, 0.094) * lobe(z - 0.375, 0.322)
    fibres = window(u, 0.277, 0.58, 0.072) * window(z, 0.42, 0.93, 0.075)
    serratus = (
        sum(lobe(z - 0.86 * (u - 0.36) - k, 0.049) for k in (0.46, 0.587, 0.706))
        * fibres
    )
    # Curved lower border and oblique clavicular fibres converge at the axilla.
    edge = 0.79 + 0.23 * (u - 0.19) ** 2 + 0.086 * _ease((u - 0.30) * 4)
    pec = lobe(z - edge - 0.166, 0.193) * np.exp(-(((u - 0.245) / 0.259) ** 4))
    pec *= _ease(u / 0.063) * _ease((z - edge + 0.055) / 0.106)
    rim = groove(z, edge, 0.037, 0.09) * window(u, 0.006, 0.592, 0.062)
    sternum = groove(u, 0.001, 0.042, 0.1) * window(z, 0.71, 1.47, 0.18)
    navel = lobe(x, 0.03) * lobe(z - 0.182, 0.041)
    fold = groove(u, 0.209 + 0.79 * z, 0.041, 0.12) * window(z, -0.08, 0.282, 0.10)
    clavicle = groove(z, 1.388 + 0.164 * u, 0.059, 0.30) * window(
        u, 0.028, 0.545, 0.095
    )
    depth = (
        0.036 * belly * band
        + 0.019 * oblique
        + 0.011 * serratus
        + 0.047 * pec
        + 0.009 * clavicle
    )
    lines = (
        0.010 * inner
        + 0.009 * cuts
        + 0.008 * flank
        + 0.013 * rim
        + 0.010 * sternum
        + 0.012 * fold
        + 0.025 * navel
    )
    crease = np.clip(
        0.59 * inner
        + 0.33 * cuts
        + 0.40 * flank
        + 0.67 * rim
        + 0.66 * sternum
        + 0.29 * fold
        + 0.86 * navel,
        0,
        1,
    )
    keep = window(z, -0.08, 1.59, 0.106) * _ease((0.66 - u) * 9)
    return (
        (depth - lines) * keep,
        crease * keep,
        np.clip((pec + 0.58 * belly + 0.55 * oblique) * keep, 0, 1),
    )


def _relief():
    u = (np.arange(640) + 0.5) / 640
    x, z = np.meshgrid((u - 0.5) * 1.5, u * 1.8 - 0.14)
    return relief_texture("Anterior trunk", anatomy(x, z))


def relief_texture(label, fields, *, span=0.14):
    """Pack a signed height, positive crease and sheen map into a native image."""
    import bpy

    h, shade, shine = fields
    tex = bpy.data.images.new(
        label + " | relief, occlusion, sheen",
        width=h.shape[1],
        height=h.shape[0],
        alpha=False,
        float_buffer=False,
    )
    tex.colorspace_settings.name = "Non-Color"
    values = np.stack((0.5 + h / span, shade, shine, np.ones_like(h)), axis=-1)
    tex.pixels.foreach_set(np.clip(values, 0, 1).astype("f").ravel())
    tex.update()
    tex.pack()
    return tex


def _surface(skin, tex, amp, *, chart_name=ATTR):
    """After subdivision, advect the rest chart and displace actual surface normals."""
    import bpy

    t = bpy.data.node_groups.new("AW | Muscle envelope", "GeometryNodeTree")
    t.interface.new_socket(
        name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"
    )
    t.interface.new_socket(
        name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"
    )

    def new(name, x, y):
        n = t.nodes.new(name)
        n.location = (x, y)
        return n

    link = t.links.new
    src = new("NodeGroupInput", -280, 250)
    out = new("NodeGroupOutput", 940, 250)
    uv = new("GeometryNodeInputNamedAttribute", -720, -30)
    uv.data_type = "FLOAT_VECTOR"
    uv.inputs["Name"].default_value = chart_name
    vec = new("ShaderNodeSeparateXYZ", -438, -310)
    link(uv.outputs["Attribute"], vec.inputs[0])
    height = new("GeometryNodeImageTexture", -440, -35)
    height.inputs["Image"].default_value = tex
    height.interpolation = "Cubic"
    link(uv.outputs["Attribute"], height.inputs["Vector"])
    red = new("ShaderNodeSeparateXYZ", -214, -66)
    link(height.outputs[0], red.inputs[0])
    move = new("ShaderNodeMath", -18, -58)
    move.operation = "MULTIPLY_ADD"
    link(red.outputs[0], move.inputs[0])
    move.inputs[1].default_value = amp
    move.inputs[2].default_value = -amp * 0.5
    multiply = new("ShaderNodeMath", 168, -65)
    multiply.operation = "MULTIPLY"
    link(move.outputs[0], multiply.inputs[0])
    link(vec.outputs["Z"], multiply.inputs[1])
    normal = new("GeometryNodeInputNormal", 147, 91)
    offset = new("ShaderNodeVectorMath", 366, 22)
    offset.operation = "SCALE"
    link(normal.outputs[0], offset.inputs[0])
    link(multiply.outputs[0], offset.inputs["Scale"])
    shift = new("GeometryNodeSetPosition", 639, 246)
    link(src.outputs[0], shift.inputs["Geometry"])
    link(offset.outputs[0], shift.inputs["Offset"])
    link(shift.outputs[0], out.inputs[0])
    skin.modifiers.new("Anatomical relief", "NODES").node_group = t


def _finish(mat, tex, scale, *, chart_name=ATTR):
    t = mat.node_tree
    link = t.links.new

    def new(name, x, y):
        n = t.nodes.new("ShaderNode" + name)
        n.location = (x, y)
        return n

    chart = new("Attribute", -1250, -1920)
    chart.attribute_name = chart_name
    uv = new("SeparateXYZ", -945, -2160)
    link(chart.outputs["Vector"], uv.inputs[0])
    pic = new("TexImage", -980, -1810)
    pic.image = tex
    pic.interpolation = "Cubic"
    link(chart.outputs["Vector"], pic.inputs["Vector"])
    channel = new("SeparateXYZ", -640, -1860)
    link(pic.outputs["Color"], channel.inputs[0])
    for bs in [n for n in t.nodes if n.type == "BSDF_PRINCIPLED"]:
        bump = new("Bump", 49, -1830)
        bump.inputs["Distance"].default_value = scale * 0.014
        amp = new("Math", -401, -1870)
        amp.operation = "MULTIPLY"
        link(uv.outputs[2], amp.inputs[0])
        amp.inputs[1].default_value = 0.83
        link(amp.outputs[0], bump.inputs["Strength"])
        link(channel.outputs[0], bump.inputs["Height"])
        normal = bs.inputs["Normal"]
        if normal.is_linked:
            link(normal.links[0].from_socket, bump.inputs["Normal"])
        link(bump.outputs[0], normal)
        for idx, socket, tint in (
            (1, "Base Color", (0.56, 0.436, 0.366, 1.0)),
            (2, "Roughness", (0.77, 0.77, 0.77, 1.0)),
        ):
            factor = new("Math", -368, -1850 - idx * 243)
            factor.operation = "MULTIPLY"
            link(uv.outputs[2], factor.inputs[0])
            link(channel.outputs[idx], factor.inputs[1])
            mix = new("MixRGB", 60, -1870 - idx * 230)
            mix.blend_type = "MULTIPLY"
            mix.inputs[2].default_value = tint
            link(factor.outputs[0], mix.inputs[0])
            dest = bs.inputs[socket]
            if dest.is_linked:
                link(dest.links[0].from_socket, mix.inputs[1])
            elif socket == "Roughness":
                mix.inputs[1].default_value = (*([dest.default_value] * 3), 1.0)
            else:
                mix.inputs[1].default_value = dest.default_value[:]
            link(mix.outputs[0], dest)


def build(
    rig,
    body,
    skin,
    layers=(),
    *,
    chest=1.06,
    waist=0.94,
    shoulder=1.062,
    depth=1.05,
    definition=1.0,
    arms=0.64,
):
    """New bind surface, shared clothing silhouette and a post-skin displacement chart.
    Call once in an isolated actor copy. Leave the rig and facial socket untouched.
    """
    if (
        not 0 < definition <= 1.6
        or not 0 <= arms <= 1.5
        or body.data.attributes.get(ATTR)
    ):
        raise ValueError("Expected unmodified carrier and bounded anatomical strengths")
    warp = taper(rig, chest=chest, waist=waist, shoulder=shoulder, depth=depth)
    bones = rig.data.bones
    hp = np.array(bones["spine04"].head_local)
    h = bones["spine01"].head_local.z - hp[2]
    base = array(body.data.shape_keys.reference_key.data, "co").astype(float)
    coords = warp(base)

    def support(*prefixes):
        ids = {g.index for g in body.vertex_groups if g.name.startswith(prefixes)}
        return np.array(
            [
                sum(g.weight for g in v.groups if g.group in ids)
                for v in body.data.vertices
            ]
        )

    arm_change = np.zeros_like(coords)
    for side in (".L", ".R"):
        groups = [
            {
                g.index
                for g in body.vertex_groups
                if g.name.startswith(k) and g.name.endswith(side)
            }
            for k in ("upperarm", "lowerarm")
        ]
        w = np.array(
            [
                [sum(g.weight for g in v.groups if g.group in ids) for ids in groups]
                for v in body.data.vertices
            ]
        )
        joints = np.asarray(
            [
                bones[name + side].head_local[:]
                for name in ("upperarm01", "lowerarm01", "wrist")
            ]
        )
        offset, _ = radial_fields(
            base, w, joints, (np.sign(joints[0, 0]), 0, 0), gain=arms
        )
        arm_change += offset
    # Keep contacts and facial registration invariant, including when an arm
    # crosses the height of a chest station in the bind pose.
    w = support("spine", "breast", "pelvis", "clavicle", "shoulder", "upperarm", "root")
    delta = (coords - base) * w[:, None] + arm_change
    peak = rest_change(body, rig, lambda p: p + delta)
    updated = {}
    for obj in layers:
        if obj.type == "MESH" and obj != skin and obj != body:
            updated[obj.name] = float(rest_change(obj, rig, warp))
    x, y, z = ((base - hp) / h).T
    gate = support("spine", "breast", "clavicle", "root")
    gate *= (
        _ease((-y - 0.14) * 5)
        * _ease((0.70 - abs(x)) * 10)
        * _ease((1.65 - z) * 9)
        * _ease((z + 0.115) * 10)
    )
    chart = np.column_stack([x / 1.50 + 0.5, (z + 0.14) / 1.80, gate])
    attr = body.data.attributes.new(ATTR, "FLOAT_VECTOR", "POINT")
    attr.data.foreach_set("vector", chart.astype("f").ravel())
    body.data.update()
    tex = _relief()
    height = h * float(rig.matrix_world.to_scale().z) * definition
    _surface(skin, tex, 0.14 * height)
    for m in set(body.data.materials):
        if m and m.node_tree:
            _finish(m, tex, height)
    return dict(
        peak=float(peak),
        arm_peak=float(np.linalg.norm(arm_change, axis=1).max()),
        mapped=int(np.count_nonzero(gate)),
        layers=updated,
    )
