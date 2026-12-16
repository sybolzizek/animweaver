"""Packed parametric textile maps for native Blender materials."""

import numpy as np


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
