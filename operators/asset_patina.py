"""Object-space microfinish for a Blender Principled material."""


def microfinish(
    material, *, scale, colors, roughness, metallic, height, grain=(1, 1, 1)
):
    tree = material.node_tree
    shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    link = tree.links.new

    def node(kind, x, y):
        n = tree.nodes.new("ShaderNode" + kind)
        n.location = (x, y)
        return n

    coord = node("TexCoord", -1400, 0).outputs["Object"]

    def noise(src, frequency, y):
        n = node("TexNoise", -930, y)
        n.inputs["Scale"].default_value = scale * frequency
        n.inputs["Detail"].default_value = 5
        n.inputs["Roughness"].default_value = 0.62
        link(src, n.inputs["Vector"])
        return n.outputs["Fac"]

    broad = noise(coord, 1, 420)
    stretch = node("VectorMath", -1180, -280)
    stretch.operation = "MULTIPLY"
    stretch.inputs[1].default_value = grain
    link(coord, stretch.inputs[0])
    fine = noise(stretch.outputs[0], 28, -220)

    def ramp(src, stops, y):
        n = node("ValToRGB", -580, y)
        r = n.color_ramp
        r.elements.remove(r.elements[1])
        for i, (pos, val) in enumerate(stops):
            e = r.elements.new(pos) if i else r.elements[0]
            e.position = pos
            e.color = (*(val if isinstance(val, tuple) else (val,) * 3), 1)
        link(src, n.inputs[0])
        return n.outputs[0]

    for key, stops, y in [
        ("Base Color", colors, 650),
        ("Metallic", metallic, 340),
        ("Roughness", roughness, 30),
    ]:
        link(ramp(broad, stops, y), shader.inputs[key])
    bump = node("Bump", -400, -300)
    bump.inputs["Distance"].default_value = height
    bump.inputs["Strength"].default_value = 0.32
    link(fine, bump.inputs["Height"])
    link(bump.outputs[0], shader.inputs["Normal"])
    return material
