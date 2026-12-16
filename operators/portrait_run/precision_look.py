"""Reference-scaled skin and optical finish for the Blender portrait worker."""

import sys
from pathlib import Path
import numpy as np


def iris(rgb, pigment, x, y):
    r = np.hypot(x, y)
    a = np.arctan2(y, x)
    # Angular fibres, collarette and softly feathered limbus, all in iris UV mm.
    phase = a + 0.009 * np.sin(a * 23 + r * 1.8)
    fibres = (
        0.19 * np.cos(98 * phase + 1.3 * r)
        + 0.12 * np.sin(151 * a - 0.6 * r)
        + 0.14 * np.cos(43 * a + r)
    )
    collarette = np.exp(-(((r - 3.27 - 0.12 * np.sin(a * 15)) / 0.33) ** 2))
    iris = (1 + fibres + 0.31 * collarette)[..., None] * pigment
    iris *= (1 - 0.68 * np.clip((r - 4.7) / 0.95, 0, 1))[..., None]
    iris = 0.003 + iris * np.clip((r - 2.4) / 0.41, 0, 1)[..., None]
    t = np.clip((r - 5.5) / 0.67, 0, 1)[..., None]
    out = (1 - t) * iris + t * rgb
    return out * (1 - 0.35 * np.clip((y + 0.9) / 4.5, 0, 1))[..., None]


def install(d, head, tree, bs, tex):
    import bpy as b

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "surface_edit"))
    from blender_micro_surface import micro_surface

    image = b.data.images.load(str(d / "Relief.png"))
    image.colorspace_settings.name = "Non-Color"
    image.pack()
    relief = b.data.textures.new("Fused relief", type="IMAGE")
    relief.image = image
    relief.extension = "EXTEND"
    sub = head.modifiers["Smooth surface"]
    sub.levels = sub.render_levels = 3
    group = head.vertex_groups.new(name="Cutaneous relief")
    group.add(list(range(3931)), 1.0, "REPLACE")
    m = head.modifiers.new("Reference relief", "DISPLACE")
    m.vertex_group = group.name
    m.texture = relief
    m.texture_coords = "UV"
    m.uv_layer = "FLAME"
    m.direction = "NORMAL"
    m.mid_level = 32768 / 65535
    m.strength = 0.01 * 65535 / 50000
    with np.load(d / "volume.npz") as data:
        k = float(np.clip((data["texture"] - 0.006) / 0.034, 0, 1))
    coord = tree.nodes.new("ShaderNodeTexCoord").outputs["Object"]
    micro_surface(
        tree,
        bs,
        tex.outputs[0],
        coord,
        oil=0.36 + 0.12 * k,
        pigment_weight=0.075 + 0.19 * k,
        spot_weight=0.038 + 0.11 * k,
        spacing=0.0048 + 0.0012 * k,
        depth=0.00019 + 0.00034 * k,
    )
    # Keep the native subsurface response at this scene scale.
    socket = bs.inputs["Subsurface Weight"]
    mul = tree.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    tree.links.new(socket.links[0].from_socket, mul.inputs[0])
    mul.inputs[1].default_value = 0.53
    tree.links.new(mul.outputs[0], socket)
    glass = b.data.materials["Corneal film"]
    for node in glass.node_tree.nodes:
        if node.type == "MIX_SHADER" and not node.inputs[0].is_linked:
            node.inputs[0].default_value = 0.042
    head["reference_texture_gain"] = k


def verify_displacement(head):
    import bpy as b

    def points():
        b.context.view_layer.update()
        mesh = head.evaluated_get(b.context.evaluated_depsgraph_get()).data
        v = np.empty((len(mesh.vertices), 3), "f")
        mesh.vertices.foreach_get("co", v.ravel())
        return v

    m = head.modifiers["Reference relief"]
    if not m.show_render or not m.show_viewport or not m.texture.image.packed_file:
        raise ValueError("Missing displacement")
    live = points()
    try:
        m.show_viewport = False
        delta = np.linalg.norm(live - points(), axis=1) * 100
    finally:
        m.show_viewport = True
        b.context.view_layer.update()
    print(
        "Evaluated displacement mm",
        np.percentile(delta, [50, 95, 99, 100]),
        "moved >10um",
        np.sum(delta > 0.01),
    )
    if (
        not np.isfinite(delta).all()
        or np.sum(delta > 0.01) < 100
        or delta.max() > 0.54
        or np.median(delta) > 0.08
    ):
        raise ValueError("Unexpected displacement range or scale")
