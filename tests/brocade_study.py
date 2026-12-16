"""Material study using the frozen cloth as input. No source files overwritten."""

import bpy as b
from mathutils import Vector
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.freeform import sheet, path
from operators.textile import textile

out = Path(sys.argv[-1]).resolve()
out.mkdir()
s = b.context.scene
sin, cos, pi = np.sin, np.cos, np.pi
rng = np.random.default_rng(991)


def line(x, w):
    return np.exp(-((x / w) ** 2))


def motif(x, y):
    a = 2 * pi * x
    z = 2 * pi * y
    petal = np.abs(np.cos(a / 2)) ** 1.4
    w = cos(z - 3.7 * petal)
    v = cos(z + 3.7 * petal)
    return np.maximum.reduce(
        [
            line(w - 0.65, 0.14),
            0.85 * line(v + 0.42, 0.11),
            0.64 * line(w - 0.18, 0.14),
            0.5 * line(v + 0.16, 0.12),
        ]
    )


def cloth(name, base, pattern, kind):
    v, u = np.mgrid[0:1:1536j, 0:1:1024j].astype("f")
    x = u * 7 + 0.24 * sin(13 * v)
    y = v * 10 + 0.14 * sin(35 * u)
    r = 0.59 * motif(x, y) + 0.18 * motif(x * 2, y * 2)
    g = 0 * u
    if kind in ("Facing", "Cuff", "Band"):
        if kind == "Facing":
            a = u * 6.5
            t = v * 18
        elif kind == "Cuff":
            a = (1 - u) * 5.2
            t = v * 11
        else:
            a = u
            t = v * 16
        r = 0.55 * motif(a * 2, t)
        m = abs(a - 0.5)
        g = np.maximum(line(m - 0.42, 0.027), 0.72 * line(m - 0.35, 0.012))
        flute = abs((t + 0.5) % 1 - 0.5) + 1.4 * m
        jewel = line(flute - 0.36, 0.029) + 0.8 * line(flute - 0.24, 0.019)
        g = np.maximum(g, jewel * (0.34 if kind == "Band" else 0.92))
        if kind == "Band":
            g = np.maximum(g, line(abs(v - 0.085) - 0.009, 0.002))
    elif kind == "Sleeve":
        r *= 0.77
        g = 0.48 * line(u - 0.748, 0.004)
    fiber = (
        0.31
        + 0.08 * sin(2 * pi * (u * 254 + v * 78))
        + 0.11 * cos(2 * pi * (v * 379 - u * 169))
        + rng.normal(0, 0.046, u.shape)
    )
    return textile(
        name,
        np.stack([r, g, fiber], 2),
        base,
        pattern,
        (0.89, 0.49, 0.114),
        0.59,
        0.13,
        0.0017,
    )


robe = b.data.objects["Sewn robe"]
robe.data.materials.clear()
for m in [
    cloth("Damask", (0.009, 0.023, 0.046), (0.036, 0.105, 0.142), "Body"),
    cloth("Facing", (0.009, 0.014, 0.029), (0.062, 0.081, 0.104), "Facing"),
    cloth("Sleeve", (0.008, 0.021, 0.049), (0.031, 0.079, 0.14), "Sleeve"),
    cloth("Cuff", (0.012, 0.026, 0.045), (0.032, 0.092, 0.12), "Cuff"),
]:
    robe.data.materials.append(m)
ids = []
for i in range(4):
    ids.extend(
        np.repeat((np.arange(26) < 4 if i % 2 == 0 else np.zeros(26)).astype(int), 46)
    )
    ids.extend(np.repeat(2 + (np.arange(26) >= 21), 16))
assert len(ids) == len(robe.data.polygons)
robe.data.polygons.foreach_set("material_index", np.asarray(ids, "i"))
for o in s.objects:
    if o.name.startswith("Braid"):
        o.hide_render = True
        o.hide_set(True)
light = (
    b.data.objects["Underlayer"]
    .data.materials[0]
    .node_tree.nodes.get("Principled BSDF")
)
light.inputs[0].default_value = (0.318, 0.413, 0.46, 1)
stole = cloth("Azure", (0.028, 0.088, 0.187), (0.101, 0.221, 0.321), "Band")


def strip(name, grid, material):
    v, f, uv = sheet(grid)
    me = b.data.meshes.new(name)
    me.from_pydata(v.tolist(), [], f.tolist())
    me.update()
    me.uv_layers.new().data.foreach_set("uv", uv[f].astype("f").ravel())
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    ob = b.data.objects.new(name, me)
    s.collection.objects.link(ob)
    me.materials.append(material)
    thick = ob.modifiers.new("Woven selvedge", "SOLIDIFY")
    thick.thickness = 0.016
    bevel = ob.modifiers.new("Round", "BEVEL")
    bevel.width = 0.005
    bevel.segments = 3


for side in [-1, 1]:
    p = path(
        [
            (0.58, -0.61, -0.68),
            (0.519, -0.568, 0.023),
            (0.49, -0.44, 0.68),
            (0.488, -0.41, 1.21),
            (0.515, -0.32, 1.548),
            (0.497, -0.156, 1.722),
            (0.5, 0.013, 1.781),
            (0.507, 0.231, 1.645),
            (0.523, 0.379, 1.38),
            (0.49, 0.456, 0.54),
            (0.542, 0.535, -0.68),
        ],
        160,
    )
    t, u = np.mgrid[-1:1:19j, 0:1:160j]
    g = np.broadcast_to(p, (19, 160, 3)).copy()
    g[:, :, 0] += 0.112 * t + 0.03 * sin(12 * u + side)
    g[:, :, 0] *= side
    g[:, :, 1] += 0.016 * cos(4 * t + sin(9 * u)) + 0.024 * t
    g[:, :, 2] -= 0.041 * t * line(u - 0.52, 0.086)
    strip("Mantle", g, stole)
s.cycles.samples = 32
s.render.resolution_x = 1600
s.render.resolution_y = 1120
s.world.color = (0.015, 0.024, 0.047)
lights = [o for o in s.objects if o.type == "LIGHT"]
for o in lights:
    if o.location.y > 0:
        o.data.energy = 920
        o.data.color = (0.35, 0.66, 1)
    elif o.location.x < 0:
        o.data.energy = 340
        o.data.color = (0.97, 0.86, 0.75)
    else:
        o.data.energy = 83
        o.data.color = (0.36, 0.6, 1)
cam = s.camera
for name, ang, width, z in [
    ("Studio", -0.22, 4.85, 0.72),
    ("Detail", 0.13, 1.75, 1.27),
    ("Storm", -0.23, 3.28, 1.01),
]:
    if name == "Storm":
        for o in lights:
            if o.location.y < 0:
                o.data.energy *= 0.23
        b.ops.object.light_add(type="AREA", location=(-1.72, -0.78, 1.84))
        rim_light = b.context.object
        rim_light.data.color = (1, 0.36, 0.07)
        rim_light.data.energy = 128
        rim_light.data.size = 0.65
        rim_light.rotation_euler = (
            (Vector((0, 0, 1)) - rim_light.location).to_track_quat("-Z", "Y").to_euler()
        )
    cam.location = (
        14 * sin(ang),
        -14 * cos(ang),
        z + (0.84 if name != "Storm" else -1.5),
    )
    cam.rotation_euler = (
        (Vector((0, 0, z)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    )
    cam.data.ortho_scale = width
    s.render.filepath = "//" + name + ".png"
    if name == "Studio":
        b.ops.wm.save_as_mainfile(filepath=str(out / "Brocade.blend"), compress=True)
    b.ops.render.render(write_still=True)
