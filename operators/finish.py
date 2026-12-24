"""Object-space finish variation for unwrapped or UV-less rigid assets."""


def finish(
    name,
    colors,
    rough,
    scale,
    grain,
    depth,
    metal=0.0,
    scatter=0.0,
    cells=False,
    stretch=(1, 1, 1),
    *,
    rest_attribute=None,
    relief=None,
    tint_attribute=None,
    tint=(1, 1, 1),
):
    import bpy

    m = bpy.data.materials.new(name)
    m.use_nodes = True
    tree = m.node_tree
    bs = tree.nodes.get("Principled BSDF")
    link = tree.links.new

    def node(t, x, y):
        n = tree.nodes.new("ShaderNode" + t)
        n.location = (x, y)
        return n

    coord = node("TexCoord", -1150, 100)
    mul = node("VectorMath", -950, 100)
    mul.operation = "MULTIPLY"
    if rest_attribute:
        rest = node("Attribute", -1170, 290)
        rest.attribute_name = rest_attribute
        link(rest.outputs["Vector"], mul.inputs[0])
    else:
        link(coord.outputs["Object"], mul.inputs[0])
    mul.inputs[1].default_value = stretch

    def texture(freq, y, cell=False):
        tex = node("TexVoronoi" if cell else "TexNoise", -730, y)
        link(mul.outputs[0], tex.inputs["Vector"])
        tex.inputs["Scale"].default_value = freq
        if cell:
            tex.feature = "DISTANCE_TO_EDGE"
        else:
            tex.inputs["Detail"].default_value = 5
            tex.inputs["Distortion"].default_value = 0.35
        return tex.outputs[0]

    color = texture(scale, 580)
    grainmap = texture(grain, -260, cells)
    ramp = node("ValToRGB", -390, 580)
    link(color, ramp.inputs[0])
    for i, (pos, c) in enumerate(colors):
        elem = (
            ramp.color_ramp.elements[i] if i < 2 else ramp.color_ramp.elements.new(pos)
        )
        elem.position = pos
        elem.color = (*c, 1)
    if tint_attribute:
        mask = node("Attribute", -450, 870)
        mask.attribute_name = tint_attribute
        mix = node("MixRGB", -100, 610)
        mix.blend_type = "MULTIPLY"
        link(mask.outputs["Fac"], mix.inputs[0])
        link(ramp.outputs[0], mix.inputs[1])
        mix.inputs[2].default_value = (*tint, 1)
        link(mix.outputs[0], bs.inputs[0])
    else:
        link(ramp.outputs[0], bs.inputs[0])
    rate = node("MapRange", -285, 210)
    rate.inputs[1].default_value = 0.25
    rate.inputs[2].default_value = 0.75
    rate.inputs[3].default_value = rough[0]
    rate.inputs[4].default_value = rough[1]
    link(texture(scale * 4, 160), rate.inputs[0])
    link(rate.outputs[0], bs.inputs["Roughness"])
    bump = node("Bump", -265, -180)
    bump.inputs["Distance"].default_value = depth
    bump.inputs["Strength"].default_value = 0.32
    link(grainmap, bump.inputs["Height"])
    if relief:
        frequency, amplitude = relief
        mid = node("Bump", -465, -540)
        mid.inputs["Distance"].default_value = amplitude
        mid.inputs["Strength"].default_value = 0.45
        link(texture(frequency, -560), mid.inputs["Height"])
        link(mid.outputs[0], bump.inputs["Normal"])
    link(bump.outputs[0], bs.inputs["Normal"])
    bs.inputs["Metallic"].default_value = metal
    if scatter:
        bs.inputs["Subsurface Weight"].default_value = 0.55
        bs.inputs["Subsurface Scale"].default_value = scatter
        bs.inputs["Subsurface Radius"].default_value = (0.5, 1.0, 0.78)
        bs.inputs["Coat Weight"].default_value = 0.23
    return m
