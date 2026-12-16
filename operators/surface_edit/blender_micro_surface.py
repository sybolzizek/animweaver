"""Blender shader overlay using a shared cavity field, in local metres."""


def micro_surface(
    tree,
    shader,
    color,
    vector,
    oil,
    *,
    pigment_weight=0.68,
    spot_weight=0.53,
    spacing=0.00065,
    depth=0.000075,
):
    """Connect cavity tint, relief, roughness and scatter. Pass output sockets."""
    if not (0 < depth < spacing < float("inf")):
        raise ValueError("Expected positive depth below spacing")

    def node(kind, x, y):
        n = tree.nodes.new("ShaderNode" + kind)
        n.location = (x, y)
        return n

    def put(socket, v):
        if isinstance(v, (int, float, tuple)):
            socket.default_value = v
        else:
            tree.links.new(v, socket)

    def math(op, a, b, y):
        n = node("Math", a.node.location.x + 195 if hasattr(a, "node") else -350, y)
        n.operation = op
        put(n.inputs[0], a)
        put(n.inputs[1], b)
        return n.outputs[0]

    def noise(scale, y):
        n = node("TexNoise", -1750, y)
        put(n.inputs[0], vector)
        put(n.inputs["Scale"], scale)
        put(n.inputs["Detail"], 3.3)
        put(n.inputs["Roughness"], 0.64)
        return n.outputs[0]

    def ramp(x, stops, y):
        n = node("ValToRGB", -1440, y)
        put(n.inputs[0], x)
        r = n.color_ramp
        for i, (t, c) in enumerate(stops):
            e = r.elements[i] if i < 2 else r.elements.new(t)
            e.position = t
            e.color = (*c, 1.0)
        return n.outputs[0]

    def mix(a, b, weight, x, y):
        n = node("MixRGB", x, y)
        n.blend_type = "MULTIPLY"
        for i, v in enumerate((weight, a, b)):
            put(n.inputs[i], v)
        return n.outputs[0]

    pore = node("TexVoronoi", -1750, -920)
    put(pore.inputs[0], vector)
    put(pore.inputs["Scale"], 1 / spacing)
    pit = ramp(pore.outputs["Distance"], [(0.02, (1.0,) * 3), (0.29, (0.0,) * 3)], -920)
    grain = noise(1.3 / spacing, -420)
    pigment = ramp(
        noise(0.32 / spacing, 250),
        [
            (0.25, (0.39, 0.24, 0.18)),
            (0.72, (1.28, 1.25, 1.2)),
            (0.42, (0.77, 0.61, 0.51)),
        ],
        250,
    )
    spots = ramp(
        noise(0.106 / spacing, 640),
        [(0.25, (0.26, 0.12, 0.07)), (0.44, (1.0, 1.0, 1.0))],
        640,
    )
    base = mix(
        mix(color, pigment, pigment_weight, -1040, 260), spots, spot_weight, -820, 440
    )
    put(
        shader.inputs["Base Color"],
        mix(
            base, (0.42, 0.29, 0.23, 1.0), math("MULTIPLY", pit, 0.66, -810), -550, 340
        ),
    )
    rough = math("ADD", math("MULTIPLY", grain, 0.26, -360), 0.395, -300)
    rough = math("ADD", rough, math("MULTIPLY", pit, 0.17, -620), -340)
    put(
        shader.inputs["Roughness"],
        math("SUBTRACT", rough, math("MULTIPLY", oil, 0.15, 720), -300),
    )
    put(
        shader.inputs["Subsurface Weight"],
        math("SUBTRACT", 0.23, math("MULTIPLY", pit, 0.11, -1030), -1050),
    )
    bump = node("Bump", -460, -720)
    put(
        bump.inputs["Height"],
        math("SUBTRACT", grain, math("MULTIPLY", pit, 0.72, -1250), -530),
    )
    put(bump.inputs["Distance"], depth)
    put(bump.inputs["Strength"], 0.56)
    put(shader.inputs["Normal"], bump.outputs[0])


def surface_breakup(
    tree,
    shader,
    vector,
    *,
    spacing,
    depth,
    contrast,
    roughness_span,
    stretch=(1.0, 1.0, 1.0),
):
    """Layer object-space grain over an existing Principled surface, retaining its maps."""
    import math

    if (
        not all(math.isfinite(v) and v > 0 for v in (spacing, *stretch))
        or len(stretch) != 3
    ):
        raise ValueError("invalid spatial scale")
    if not (0 <= contrast <= 1 and 0 <= roughness_span <= 1 and 0 <= depth <= spacing):
        raise ValueError("invalid relief")

    def node(kind, x, y):
        n = tree.nodes.new("ShaderNode" + kind)
        n.location = (x, y)
        return n

    def put(socket, value):
        if hasattr(value, "node"):
            tree.links.new(value, socket)
        else:
            socket.default_value = value

    def prior(socket):
        return socket.links[0].from_socket if socket.is_linked else socket.default_value

    vec = node("VectorMath", -1500, -1750)
    vec.operation = "MULTIPLY"
    put(vec.inputs[0], vector)
    put(vec.inputs[1], stretch)
    tex = node("TexNoise", -1260, -1750)
    put(tex.inputs[0], vec.outputs[0])
    put(tex.inputs["Scale"], 1 / spacing)
    put(tex.inputs["Detail"], 2.3)
    grain = tex.outputs[0]
    bump = node("Bump", -600, -1740)
    normal = shader.inputs["Normal"]
    if normal.is_linked:
        put(bump.inputs["Normal"], prior(normal))
    put(bump.inputs["Height"], grain)
    put(bump.inputs["Distance"], depth)
    put(bump.inputs["Strength"], 0.68)
    put(normal, bump.outputs[0])
    for j, (name, span) in enumerate(
        [("Roughness", roughness_span), ("Base Color", contrast)]
    ):
        n = node("Math", -1020, -2100 - j * 260)
        n.operation = "MULTIPLY_ADD"
        for i, v in enumerate((grain, span, j - span * 0.5)):
            put(n.inputs[i], v)
        slot = shader.inputs[name]
        mix = node("MixRGB" if j else "Math", -680, -2100 - j * 260)
        if j:
            mix.blend_type = "MULTIPLY"
            put(mix.inputs[0], 1.0)
        else:
            mix.operation = "ADD"
            mix.use_clamp = True
        put(mix.inputs[j], prior(slot))
        put(mix.inputs[j + 1], n.outputs[0])
        put(slot, mix.outputs[0])
