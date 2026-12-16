"""Procedural robe shoulders, woven binding and draped scarf for head studies."""

import bpy as b
import numpy as np


def fabric(name, base, contrast, sheen=0.3):
    m = b.data.materials.new(name)
    m.use_nodes = True
    nodes = m.node_tree.nodes
    link = m.node_tree.links.new
    bs = nodes["Principled BSDF"]
    bs.inputs["Roughness"].default_value = 0.71
    bs.inputs["Sheen Weight"].default_value = sheen
    grain = nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 8.5
    grain.inputs["Detail"].default_value = 6
    grain.inputs["Roughness"].default_value = 0.72
    coord = nodes.new("ShaderNodeTexCoord")
    link(coord.outputs["Object"], grain.inputs[0])
    ramp = nodes.new("ShaderNodeValToRGB")
    for stop, color, pos in zip(
        ramp.color_ramp.elements, [base, contrast], [0.26, 0.74]
    ):
        stop.color = (*color, 1.0)
        stop.position = pos
    link(grain.outputs[0], ramp.inputs[0])
    link(ramp.outputs[0], bs.inputs[0])
    bump = nodes.new("ShaderNodeBump")
    fine = nodes.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = 180.0
    fine.inputs["Detail"].default_value = 2.4
    link(coord.outputs["Object"], fine.inputs[0])
    bump.inputs["Strength"].default_value = 0.48
    bump.inputs["Distance"].default_value = 0.004
    link(fine.outputs[0], bump.inputs["Height"])
    link(bump.outputs[0], bs.inputs["Normal"])
    return m


def sheet(name, coords, mats, slots=None):
    rows, n, _ = coords.shape
    mesh = b.data.meshes.new(name)
    quad = [
        (j * n + i, (j + 1) * n + i, (j + 1) * n + (i + 1) % n, j * n + (i + 1) % n)
        for j in range(rows - 1)
        for i in range(n)
    ]
    mesh.from_pydata(coords.reshape(-1, 3).tolist(), [], quad)
    mesh.update()
    obj = b.data.objects.new(name, mesh)
    b.context.collection.objects.link(obj)
    for m in mats:
        mesh.materials.append(m)
    if slots is not None:
        mesh.polygons.foreach_set("material_index", np.repeat(slots, n).astype("i"))
    mesh.polygons.foreach_set("use_smooth", [True] * len(quad))
    solid = obj.modifiers.new("Folded seam", "SOLIDIFY")
    solid.thickness = 0.017
    sm = obj.modifiers.new("Woven edge", "SUBSURF")
    sm.levels = sm.render_levels = 1


def install(silk):
    if silk:
        base = fabric("Moonstone silk", (0.46, 0.52, 0.61), (0.79, 0.79, 0.81), 0.36)
        trim = fabric("Celadon binding", (0.05, 0.115, 0.18), (0.17, 0.34, 0.44))
        thread = fabric("Pale gilt", (0.4, 0.19, 0.048), (0.96, 0.71, 0.33))
    else:
        base = fabric(
            "Tarnished ochre damask", (0.083, 0.041, 0.021), (0.31, 0.155, 0.048)
        )
        trim = fabric("Earth binding", (0.035, 0.018, 0.012), (0.105, 0.07, 0.045))
        thread = fabric("Bronze filament", (0.24, 0.075, 0.022), (0.51, 0.284, 0.073))
    thread.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 0.62
    a = np.arange(192) * np.pi / 96
    sa, ca = np.sin(a), np.cos(a)
    front = np.maximum(ca, 0)
    rows = []
    slots = []
    for t in np.linspace(0.0, 1.0, 101):
        x = np.interp(
            t,
            [0, 0.08, 0.17, 0.33, 0.54, 0.7, 1],
            [0.737, 0.795, 0.90, 1.34, 2.02, 2.46, 2.64],
        )
        y = np.interp(t, [0, 0.1, 0.35, 0.72, 1], [0.855, 0.94, 1.17, 1.43, 1.58])
        z = np.interp(
            t,
            [0, 0.12, 0.35, 0.52, 0.72, 1],
            [-0.887, -1.079, -1.345, -1.54, -1.885, -3.9],
        )
        # The neckline sweeps down over the sternum and remains high at the nape.
        notch = front**3 * (1 - 0.72 * np.abs(sa - 0.09)) * (1.15 if silk else 0.31)
        z = z - notch * (1 - 0.73 * t) - 0.074 * ca
        f = (
            0.043 * np.sin(15 * a + 2.5 * t)
            + 0.019 * np.sin(29 * a - 5 * t)
            + 0.024 * np.cos(9 * a + 3 * t)
        ) * np.minimum(t * 2, 1)
        edge = 0.022 * np.cos(59 * t) * np.clip((0.24 - t) * 14, 0, 1)
        rows.append(
            np.stack(
                ((x + f + edge) * sa, 0.476 - (y + f + edge) * ca, z + 0.61 * f), 1
            )
        )
        if t < 1:
            i = round(t * 100)
            slots.append(
                2 if i in (2, 8, 12, 13, 21) else 1 if i < 9 or i in (15, 16) else 0
            )
    sheet("Mantle | bound collar", np.array(rows), [base, trim, thread], slots)
    if silk:
        return
    wool = fabric(
        "Smoked umber wool", (0.012, 0.007, 0.005), (0.093, 0.052, 0.026), 0.19
    )
    for j in range(3):
        rows = []
        for t in np.linspace(0.0, 1.0, 36):
            phase = a * 3 + 1.6 * j
            radius = (
                1.017
                + 0.142 * j
                + 0.159 * np.sin(t * np.pi)
                + 0.044 * np.sin(phase + 2 * t)
                + 0.018 * np.cos(14 * a + 0.8 * t)
            )
            radius += 0.025 * np.sin(5 * np.pi * t + 0.85 * np.sin(a * 4 + j))
            z = (
                -0.81
                - 0.225 * j
                - 0.40 * t
                + 0.103 * np.sin(a + j * 2.4)
                + 0.065 * np.cos(phase)
                - front**3 * 0.18
            )
            rows.append(np.stack((sa * radius, 0.432 - ca * radius, z), 1))
        sheet("Scarf | bias fold " + str(j), np.array(rows), [wool])
