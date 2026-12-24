"""Mirror an isolated RGB swatch in rest coordinates without sampling the plate background."""


def swatch(tree, texture, rect, repeat=4):
    x, y, w, h = rect
    if min(x, y) < 0 or min(w, h, repeat) <= 0 or x + w > 1 or y + h > 1:
        raise ValueError("Invalid swatch")
    link = tree.links.new

    def node(kind):
        return tree.nodes.new("ShaderNode" + kind)

    coord = node("TexCoord")
    separate = node("SeparateXYZ")
    link(coord.outputs["Generated"], separate.inputs[0])
    combine = node("CombineXYZ")
    for axis, start, width in [(0, x, w), (1, y, h)]:
        ping = node("Math")
        ping.operation = "PINGPONG"
        ping.inputs[1].default_value = 1
        scale = node("Math")
        scale.operation = "MULTIPLY_ADD"
        scale.inputs[1].default_value = repeat
        scale.inputs[2].default_value = 0
        source = separate.outputs[0 if axis == 0 else 2]
        if axis == 0:
            # Oblique coordinates retain variation on lateral faces.
            add = node("Math")
            add.operation = "MULTIPLY_ADD"
            link(separate.outputs[1], add.inputs[0])
            add.inputs[1].default_value = 0.61
            link(source, add.inputs[2])
            source = add.outputs[0]
        link(source, scale.inputs[0])
        link(scale.outputs[0], ping.inputs[0])
        out = node("Math")
        out.operation = "MULTIPLY_ADD"
        out.inputs[1].default_value = width
        out.inputs[2].default_value = start
        link(ping.outputs[0], out.inputs[0])
        link(out.outputs[0], combine.inputs[axis])
    texture.projection = "FLAT"
    link(combine.outputs[0], texture.inputs[0])
