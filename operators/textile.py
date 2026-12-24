"""Packed parametric textile maps for native Blender materials."""

import numpy as np
from .freeform import sheet


def textile(
    name, channels, base, pattern, thread, roughness=0.57, sheen=0.2, relief=0.001
):
    """R: jacquard, G: metal yarn, B: micro-height. Rows follow increasing V."""
    import bpy

    data = np.asarray(channels, dtype="f")
    if data.ndim != 3 or data.shape[2] != 3 or not np.isfinite(data).all():
        raise ValueError("Expected H x W x 3 channel map")
    h, w, _ = data.shape
    im = bpy.data.images.new(name + " masks", width=w, height=h, alpha=False)
    im.colorspace_settings.name = "Non-Color"
    rgba = np.ones((h, w, 4), "f")
    rgba[:, :, :3] = data.clip(0, 1)
    im.pixels.foreach_set(rgba.ravel())
    im.update()
    im.pack()
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    tree = m.node_tree
    bs = tree.nodes.get("Principled BSDF")
    link = tree.links.new

    def node(kind, x, y):
        n = tree.nodes.new("ShaderNode" + kind)
        n.location = (x, y)
        return n

    tex = node("TexImage", -1150, 400)
    tex.image = im
    split = node("SeparateColor", -825, 400)
    link(tex.outputs[0], split.inputs[0])
    r, g, b = split.outputs[:3]
    tint = node("MixRGB", -610, 580)
    tint.inputs[1].default_value = (*base, 1)
    tint.inputs[2].default_value = (*pattern, 1)
    link(r, tint.inputs[0])
    foil = node("MixRGB", -360, 580)
    link(g, foil.inputs[0])
    link(tint.outputs[0], foil.inputs[1])
    foil.inputs[2].default_value = (*thread, 1)
    link(foil.outputs[0], bs.inputs[0])
    link(g, bs.inputs["Metallic"])

    def mathnode(a, b, operation, x, y):
        n = node("Math", x, y)
        n.operation = operation
        for i, value in enumerate([a, b]):
            if isinstance(value, (float, int)):
                n.inputs[i].default_value = value
            else:
                link(value, n.inputs[i])
        return n.outputs[0]

    design = mathnode(r, g, "MAXIMUM", -600, 245)
    rough = mathnode(design, roughness - 0.29, "MULTIPLY", -410, 240)
    link(mathnode(roughness, rough, "SUBTRACT", -210, 240), bs.inputs["Roughness"])
    bump = node("Bump", -230, -160)
    bump.inputs["Distance"].default_value = relief
    bump.inputs["Strength"].default_value = 0.42
    link(mathnode(design, b, "ADD", -465, -120), bump.inputs["Height"])
    link(bump.outputs[0], bs.inputs["Normal"])
    bs.inputs["Sheen Weight"].default_value = sheen
    bs.inputs["Anisotropic"].default_value = 0.48
    link(node("Tangent", -480, -420).outputs[0], bs.inputs["Tangent"])
    return m


def vector_textile(name, source, width, height, *args, **kwargs):
    """Load the RGB buffer produced by weaveMaps, already in Blender row order."""
    rgb = np.fromfile(source, dtype=np.uint8).reshape(height, width, 3)
    return textile(name, rgb.astype("f") / 255.0, *args, **kwargs)


def cotton(name, color=(0.82, 0.79, 0.73), pitch=0.00052):
    import bpy

    m = bpy.data.materials.new(name)
    m.use_nodes = True
    tree = m.node_tree
    N = tree.nodes.new
    link = tree.links.new
    bs = tree.nodes.get("Principled BSDF")
    for k, v in [
        ("Roughness", 0.67),
        ("Base Color", (*color, 1)),
        ("Sheen Weight", 0.28),
        ("Anisotropic", 0.19),
    ]:
        if k in bs.inputs:
            bs.inputs[k].default_value = v
    tex = N("ShaderNodeTexCoord")
    tan = N("ShaderNodeTangent")
    tan.direction_type = "UV_MAP"
    link(tan.outputs[0], bs.inputs["Tangent"])
    sep = N("ShaderNodeSeparateXYZ")
    link(tex.outputs["UV"], sep.inputs[0])

    def math(op, a, b=0):
        t = N("ShaderNodeMath")
        t.operation = op
        link(a, t.inputs[0])
        if isinstance(b, (float, int)):
            t.inputs[1].default_value = b
        else:
            link(b, t.inputs[1])
        return t.outputs[0]

    a, b = [
        math("SINE", math("MULTIPLY", sep.outputs[i], np.pi / pitch)) for i in (0, 1)
    ]
    weave = math(
        "ADD",
        math("MAXIMUM", math("ABSOLUTE", a), math("ABSOLUTE", b)),
        math("MULTIPLY", math("MULTIPLY", a, b), 0.35),
    )
    noise = N("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 220
    link(tex.outputs["UV"], noise.inputs[0])
    link(
        math("ADD", math("MULTIPLY", noise.outputs[0], 0.18), 0.57),
        bs.inputs["Roughness"],
    )
    bump = N("ShaderNodeBump")
    bump.inputs["Distance"].default_value = pitch * 0.22
    bump.inputs["Strength"].default_value = 0.34
    link(weave, bump.inputs["Height"])
    link(bump.outputs[0], bs.inputs["Normal"])
    return m


def unit(v):
    return v / np.maximum(1e-9, np.linalg.norm(v, axis=-1, keepdims=True))


def sweep(line, normal, section):
    """T,N,3 seam with outward normals; cross section (across, lift) in m."""
    t = unit(np.gradient(line, axis=1))
    side = unit(np.cross(t, normal))
    n = unit(np.cross(side, t))
    return np.stack([line + a * side + h * n for a, h in section], axis=2)


def collar(ring, rise=0.034, fall=0.053, spread=0.042):
    """Open at centre front; left side first, top view CCW, duplicate end."""
    mid = ring[:, :-1].mean(1, keepdims=True)
    up = unit(
        np.cross(
            ring[:, len(ring[0]) // 4 : len(ring[0]) // 4 + 1] - mid,
            ring[:, len(ring[0]) // 2 : len(ring[0]) // 2 + 1] - mid,
        )
    )
    radial = ring - mid
    radial = unit(radial - up * np.sum(radial * up, axis=-1, keepdims=True))
    peak = ring + rise * up + 0.003 * radial
    v = np.linspace(-1, 1, ring.shape[1])[None, :, None]
    wing = abs(v) ** 8
    edge = (
        peak
        + radial * (0.025 + wing * 0.022)
        - up * (fall + 0.036 * wing)
        - unit(ring[:, len(v[0]) // 4 : len(v[0]) // 4 + 1] - mid) * spread * v * wing
    )
    return np.stack(
        [ring - 0.003 * up, peak, peak + 0.005 * radial, peak + 0.011 * radial, edge],
        axis=2,
    )


def patch_mesh(x):
    pts, f, _ = sheet(x[0])
    uv = []
    for axis in (0, 1):
        lengths = np.linalg.norm(np.diff(x[0], axis=axis), axis=-1)
        uv.append(
            np.cumsum(
                np.pad(lengths, ((1, 0), (0, 0)) if not axis else ((0, 0), (1, 0))),
                axis=axis,
            )
        )
    return x.reshape(len(x), len(pts), 3), f, np.stack(uv, -1).reshape(-1, 2)[f]


def topstitch(line, normal, *, pitch=0.0035, radius=0.00024, lift=0.0007):
    """Disconnected short stitches at fixed material stations on a moving edge."""
    from .sewn_motion import sample_grid

    line = np.asarray(line, float)
    if (
        pitch <= 0
        or radius <= 0
        or line.ndim != 3
        or line.shape[-1] != 3
        or line.shape[1] < 2
    ):
        raise ValueError("Invalid stitch path")
    path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line[0], axis=0), axis=1))]
    if path[-1] < pitch:
        raise ValueError("Path shorter than a stitch")
    t = np.arange(int(path[-1] / pitch))[:, None] + np.array([0.08, 0.24, 0.72, 0.92])
    u = np.interp(t * pitch, path, np.linspace(0, 1, len(path)))

    def sample(x):
        return sample_grid(np.repeat(x[:, :, None, :], 2, axis=2), u, 0, False)

    points = sample(line)
    axis = unit(np.gradient(points, axis=2))
    side = unit(np.cross(axis, sample(np.broadcast_to(normal, line.shape))))
    up = unit(np.cross(side, axis))
    angle = np.arange(5) * np.pi * 0.5
    ring = (
        side[..., None, :] * np.cos(angle)[:, None]
        + up[..., None, :] * np.sin(angle)[:, None]
    )
    centre = (
        points
        + (lift + radius * np.array([-0.75, 0.5, 0.5, -0.75]))[None, None, :, None] * up
    )
    p = centre[..., None, :] + radius * ring
    _, faces, _ = sheet(p[0, 0])
    f = faces[None] + np.arange(len(t))[:, None, None] * 20
    return p.reshape(len(line), -1, 3), f.reshape(-1, 4)
