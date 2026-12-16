"""Controlled, static surface study on the original fitted robe."""

from pathlib import Path
import sys
import bpy as b
from mathutils import Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.finish import finish
from operators.freeform import loft, sweep

out = Path(sys.argv[-1]).resolve()
out.mkdir()
s = b.context.scene
s.render.resolution_x = 1260
s.render.resolution_y = 600
s.cycles.samples = 32
c = s.camera


def shoot(name, width=1.02):
    c.data.ortho_scale = width
    c.location = (1.55, -10, 1.35)
    c.rotation_euler = (
        (Vector((0, -0.46, 0.016)) - c.location).to_track_quat("-Z", "Y").to_euler()
    )
    s.render.filepath = str(out / (name + ".png"))
    if name == "C":
        b.ops.wm.save_as_mainfile(filepath=str(out / "Clasp.blend"), compress=True)
    b.ops.render.render(write_still=True)


shoot("A")
leather = finish(
    "Oxhide",
    [(0.23, (0.009, 0.003, 0.002)), (0.75, (0.084, 0.027, 0.009))],
    (0.38, 0.66),
    24,
    235,
    0.004,
    cells=True,
    stretch=(1, 1, 1.38),
)
metal = finish(
    "Alloy",
    [(0.23, (0.18, 0.061, 0.012)), (0.74, (0.906, 0.573, 0.235))],
    (0.19, 0.48),
    37,
    486,
    0.00047,
    1,
    stretch=(1, 1, 3.5),
)
bronze = finish(
    "Oxide",
    [(0.3, (0.026, 0.015, 0.009)), (0.72, (0.18, 0.084, 0.024))],
    (0.36, 0.59),
    48,
    245,
    0.0009,
    0.87,
)
jade = finish(
    "Nephrite",
    [
        (0.27, (0.002, 0.036, 0.028)),
        (0.71, (0.324, 0.716, 0.398)),
        (0.52, (0.017, 0.238, 0.142)),
    ],
    (0.125, 0.29),
    16,
    409,
    0.00014,
    scatter=0.013,
    stretch=(1.2, 1, 2.35),
)
linen = finish(
    "Flax",
    [(0.22, (0.14, 0.055, 0.018)), (0.77, (0.57, 0.328, 0.143))],
    (0.5, 0.8),
    40,
    220,
    0.00042,
)
o = b.data.objects
o["Sash"].active_material = leather
for ob in list(s.objects):
    if ob.name.startswith(("Oval", "Binding")):
        ob.active_material = metal
o["Oval.019"].active_material = bronze
o["Oval.021"].active_material = jade
shoot("B")
for ob in list(s.objects):
    if ob.name.startswith(("Oval", "Binding")):
        ob.hide_render = True
        ob.hide_set(True)


def mesh(name, geo, m):
    v, f = geo
    me = b.data.meshes.new(name)
    me.from_pydata(v.tolist(), [], list(f))
    me.update()
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    ob = b.data.objects.new(name, me)
    s.collection.objects.link(ob)
    me.materials.append(m)
    return ob


sin, cos, pi = np.sin, np.cos, np.pi


def curve(p, r, m):
    mesh("Wire", sweep(p, r, r), m)


def ring(center, section, m, lobes=0, amt=0):
    a = np.arange(160) * pi / 80
    rings = []
    for r, d in section:
        w = r * (1 + amt * cos(lobes * a))
        rings.append(np.stack([w * cos(a), a * 0 - d, w * sin(a)], 1) + center)
    # section runs from back outer to front outer to front inner
    mesh("Setting", loft(np.array(rings)), m)


def stud(x, y, z, r, m):
    a = np.arange(24) * pi / 12
    v = np.linspace(0.01, pi - 0.01, 16)[:, None]
    mesh(
        "Bead",
        loft(
            np.stack(
                [
                    x + r * sin(v) * cos(a),
                    y + 0.72 * r * cos(v) + a * 0,
                    z + r * sin(v) * sin(a),
                ],
                2,
            ),
            True,
        ),
        m,
    )


a = np.linspace(-pi, pi, 261)
for z in [-0.098, 0.128]:
    curve(np.stack([0.586 * sin(a), -0.451 * cos(a), a * 0 + z], 1), 0.008, bronze)
    for i in range(-34, 35):
        u = np.linspace(i * 0.031 - 0.011, i * 0.031 + 0.011, 6)
        curve(
            np.stack(
                [
                    0.59 * sin(u),
                    -0.452 * cos(u) - 0.0015 * sin(np.linspace(0, pi, 6)),
                    z + (-0.018 if z > 0 else 0.018) + np.linspace(-0.001, 0.001, 6),
                ],
                1,
            ),
            0.0016,
            linen,
        )
for sign in [-1, 1]:
    for i in [1, 2, 3, 4]:
        a = sign * i * 0.359
        stud(0.59 * sin(a), -0.451 * cos(a), 0.014, 0.021, bronze)
        stud(0.59 * sin(a), -0.451 * cos(a) - 0.009, 0.014, 0.013, metal)
center = [0, -0.45, 0.014]
ring(
    center,
    [
        (0.144, 0),
        (0.146, 0.017),
        (0.142, 0.023),
        (0.127, 0.03),
        (0.11, 0.03),
        (0.098, 0.027),
        (0.07, 0.024),
        (0.001, 0.023),
    ],
    bronze,
    8,
    0.102,
)
ring(
    center,
    [
        (0.144, 0.014),
        (0.145, 0.021),
        (0.141, 0.026),
        (0.137, 0.027),
        (0.135, 0.024),
        (0.135, 0.018),
    ],
    metal,
    8,
    0.102,
)
ring(
    center,
    [
        (0.096, 0.022),
        (0.104, 0.034),
        (0.099, 0.042),
        (0.091, 0.043),
        (0.086, 0.034),
        (0.081, 0.035),
    ],
    metal,
)
ring(
    center,
    [
        (0.091, 0.029),
        (0.087, 0.045),
        (0.084, 0.051),
        (0.078, 0.052),
        (0.074, 0.047),
        (0.071, 0.031),
    ],
    bronze,
)
ring(
    center,
    [(0.081, 0.041), (0.081, 0.051), (0.079, 0.055), (0.075, 0.055), (0.073, 0.049)],
    metal,
)
ring(
    center,
    [
        (0.076, 0.045),
        (0.073, 0.055),
        (0.067, 0.061),
        (0.054, 0.069),
        (0.025, 0.076),
        (0.001, 0.077),
    ],
    jade,
)
for i in range(8):
    a = i * pi / 4
    for side in [-1, 1]:
        t = np.linspace(0, 1, 24)
        u = a + side * 0.281 * (1 - t)
        r = 0.105 + 0.04 * t**1.45
        curve(
            np.stack([r * cos(u), -0.482 - 0.002 * sin(pi * t), 0.014 + r * sin(u)], 1),
            0.0023,
            metal,
        )
    stud(0.124 * cos(a), -0.483, 0.014 + 0.124 * sin(a), 0.007, metal)
for a in np.arange(56) * pi / 28:
    stud(0.091 * cos(a), -0.494, 0.014 + 0.091 * sin(a), 0.0034, metal)
shoot("C")
s.render.resolution_y = 1050
shoot("Torso", 2.31)
