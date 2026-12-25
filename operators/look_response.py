"""Layered shader response and render passes, with no geometry edits."""


def node(tree, kind, **values):
    n = tree.nodes.new("ShaderNode" + kind)
    for key, v in values.items():
        if hasattr(v, "is_output"):
            tree.links.new(v, n.inputs[key])
        else:
            n.inputs[key].default_value = v
    return n


def source(socket):
    return socket.links[0].from_socket if socket.is_linked else socket.default_value


def scale(t, x, a, b):
    n = node(t, "Math")
    n.operation = "MULTIPLY_ADD"
    t.links.new(x, n.inputs[0])
    n.inputs[1].default_value = a
    n.inputs[2].default_value = b
    return n.outputs[0]


def remap_value(socket, gain, bias=0):
    """Apply a scalar adjustment after a live input, or to its constant value."""
    if socket.type != "VALUE" or socket.is_output:
        raise ValueError("Expected an input scalar")
    if socket.is_linked:
        tree = socket.id_data
        scaled = scale(tree, source(socket), gain, bias)
        tree.links.new(scaled, socket)
    else:
        socket.default_value = gain * socket.default_value + bias
    return source(socket)


def response_material(material, *, diffuse=1.0, gloss=1.0):
    """A reversible proposal. Keep input textures, tangent space and bump chains."""
    from math import isfinite

    if not all(isfinite(x) and x > 0 for x in (diffuse, gloss)):
        raise ValueError("Expected positive gains")
    if not material.node_tree or not any(
        n.type == "BSDF_PRINCIPLED" for n in material.node_tree.nodes
    ):
        raise ValueError("Expected a Principled BSDF surface")
    candidate = material.copy()
    tree = candidate.node_tree
    for bs in list(tree.nodes):
        if bs.type != "BSDF_PRINCIPLED":
            continue
        if diffuse != 1:
            base = bs.inputs["Base Color"]
            n = node(
                tree,
                "MixRGB",
                Fac=1.0,
                Color1=source(base),
                Color2=(diffuse, diffuse, diffuse, 1.0),
            )
            n.blend_type = "MULTIPLY"
            tree.links.new(n.outputs[0], base)
        if gloss != 1:
            for key in ("Specular IOR Level", "Sheen Weight", "Coat Weight"):
                remap_value(bs.inputs[key], gloss)
            remap_value(bs.inputs["Roughness"], gloss**-0.20)
    return candidate


def field(t, stretch, freq, warp):
    n = node(t, "VectorMath")
    n.operation = "MULTIPLY"
    t.links.new(node(t, "TexCoord").outputs["Generated"], n.inputs[0])
    n.inputs[1].default_value = stretch
    return node(
        t, "TexNoise", Vector=n.outputs[0], Scale=freq, Detail=3.0, Distortion=warp
    ).outputs["Fac"]


def surface(mat, stretch, freq, height, rough, *, warp=0.65, sheen=0.0, mid=None):
    t = mat.node_tree
    p = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")
    f = field(t, stretch, freq, warp) if mid is None else mid
    normal = p.inputs["Normal"]
    bump = node(t, "Bump", Height=f, Strength=0.52, Distance=height)
    if normal.is_linked:
        t.links.new(source(normal), bump.inputs["Normal"])
    t.links.new(bump.outputs[0], normal)
    r = p.inputs["Roughness"]
    mix = node(t, "Math")
    mix.operation = "ADD"
    mix.use_clamp = True
    if r.is_linked:
        t.links.new(source(r), mix.inputs[0])
    else:
        mix.inputs[0].default_value = r.default_value
    t.links.new(scale(t, f, rough[1], rough[0] - 0.5 * rough[1]), mix.inputs[1])
    t.links.new(mix.outputs[0], r)
    p.inputs["Sheen Weight"].default_value = sheen


def bundles(mat, pigment, spread=0.23):
    t = mat.node_tree
    p = next(n for n in t.nodes if n.type == "BSDF_HAIR_PRINCIPLED")
    if p.parametrization != "MELANIN":
        raise ValueError("melanin shader required")
    f = field(t, (1.0, 0.65, 0.23), 14, 0.36)
    t.links.new(scale(t, f, spread, pigment - spread * 0.5), p.inputs["Melanin"])
    t.links.new(scale(t, f, 0.18, 0.215), p.inputs["Roughness"])
    p.inputs["Random Color"].default_value = 0.31
    p.inputs["Random Roughness"].default_value = 0.24
    p.inputs["Radial Roughness"].default_value = 0.36


def enable_passes(layer, *, review=False):
    for key in (
        "normal",
        "diffuse_color",
        "diffuse_direct",
        "diffuse_indirect",
        "glossy_direct",
        "glossy_indirect",
        "glossy_color",
    ):
        setattr(layer, "use_pass_" + key, True)
    if review:
        for key in ("object_index", "position", "uv"):
            setattr(layer, "use_pass_" + key, True)


def save_passes(scene, path, *, full_precision=False):
    import bpy

    cfg = scene.render.image_settings
    old = (
        getattr(cfg, "media_type", None),
        cfg.file_format,
        cfg.color_depth,
        cfg.color_mode,
    )
    try:
        if old[0] is not None:
            cfg.media_type = "MULTI_LAYER_IMAGE"
        cfg.file_format = "OPEN_EXR_MULTILAYER"
        cfg.color_depth = "32" if full_precision else "16"
        bpy.data.images["Render Result"].save_render(str(path), scene=scene)
    finally:
        if old[0] is not None:
            cfg.media_type = old[0]
        cfg.file_format, cfg.color_depth, cfg.color_mode = old[1:]


def read_response(path, *, layer=None):
    import OpenImageIO as oi

    im = oi.ImageInput.open(str(path))
    if not im:
        raise OSError(path)
    parts = {}
    try:
        k = 0
        while im.seek_subimage(k, 0):
            channels = im.spec().channelnames
            prefix, name, _ = channels[0].rsplit(".", 2)
            if layer is None or layer == prefix:
                if name in parts:
                    raise ValueError("Multiple view layers, specify layer by name")
                pixels = im.read_image()
                # OIIO can sort UV.A before UV.U. Never assume storage order.
                order = {"UV": "UV", "Normal": "XYZ", "Position": "XYZ"}.get(name)
                if order:
                    axes = [c.rsplit(".", 1)[1] for c in channels]
                    parts[name] = pixels[:, :, [axes.index(c) for c in order]]
                else:
                    parts[name] = pixels[:, :, :3]
            k += 1
    finally:
        im.close()
    for key in ["Glossy", "Diffuse"]:
        parts[key] = parts[key + " Color"] * (
            parts[key + " Direct"] + parts[key + " Indirect"]
        )
    return parts


def highlight_feedback(parts, regions):
    import numpy as np

    result = {}
    for key, mask in regions.items():
        diff, spec = [
            parts[n][mask] @ [0.2126, 0.7152, 0.0722] for n in ("Diffuse", "Glossy")
        ]
        if not len(diff):
            raise ValueError(key)
        result[key] = dict(
            spec_share=float(spec.mean() / max((spec + diff).mean(), 1e-7)),
            p90=float(np.percentile(diff + spec, 90)),
        )
    return result


def skin_grain(
    obj,
    material,
    *,
    pore=0.00091,
    depth=0.00005,
    grain=0.13,
    tint=(1, 1, 1),
    specular=0.41,
    roughness=0.91,
):
    """Rest-space metric grain. Preserve upstream pigment, bump and matte transitions."""
    import numpy as np
    from .dressed_detail import array

    if min(pore, depth, grain, roughness) <= 0:
        raise ValueError("Expected positive skin dimensions")
    mesh = obj.data
    key = "aw_skin_metric"
    coords = array(mesh.vertices, "co") @ np.array(obj.matrix_world.to_3x3()).T
    a = mesh.attributes.get(key) or mesh.attributes.new(key, "FLOAT_VECTOR", "POINT")
    a.data.foreach_set("vector", coords.astype("f").ravel())
    mesh.update()
    t = material.node_tree
    pos = node(t, "Attribute")
    pos.attribute_name = key

    def noise(period, warp):
        return node(
            t,
            "TexNoise",
            Vector=pos.outputs["Vector"],
            Scale=1 / period,
            Detail=2.2,
            Distortion=warp,
        ).outputs["Fac"]

    pore_field = noise(pore, 0.13)
    mid = noise(0.004, 0.29)
    tone = noise(0.019, 0.25)
    variation = node(t, "MixRGB", Fac=0.55, Color1=mid, Color2=tone).outputs[0]
    diffuse = node(
        t,
        "MixRGB",
        Fac=variation,
        Color1=(*(v * (1 - grain) for v in tint), 1),
        Color2=(*(v * (1 + grain) for v in tint), 1),
    ).outputs[0]
    p = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")
    c = p.inputs["Base Color"]
    mult = node(t, "MixRGB", Fac=1.0, Color1=source(c), Color2=diffuse)
    mult.blend_type = "MULTIPLY"
    t.links.new(mult.outputs[0], c)
    p.inputs["Specular IOR Level"].default_value = specular
    remap_value(p.inputs["Roughness"], roughness)
    surface(material, (1, 1, 1), 1, depth, (0, 0.13), mid=mid)
    bump = node(
        t,
        "Bump",
        Height=pore_field,
        Strength=0.45,
        Distance=depth * 0.73,
        Normal=source(p.inputs["Normal"]),
    )
    t.links.new(bump.outputs[0], p.inputs["Normal"])
