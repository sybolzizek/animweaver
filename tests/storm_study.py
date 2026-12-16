from pathlib import Path
import bpy as b
import numpy as np
import sys
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.freeform import loft, sweep, path, sheet
from operators.distribution import perturb
from math import sin, cos, pi

out = Path(sys.argv[-1]).resolve()
out.mkdir()
b.ops.wm.read_factory_settings(use_empty=True)
s = b.context.scene
s.render.engine = "CYCLES"
s.cycles.samples = 4
s.cycles.use_denoising = True
s.cycles.max_bounces = 2
prefs = b.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "OPTIX"
s.cycles.device = "GPU" if any(d.use for d in prefs.devices) else "CPU"
s.render.resolution_x = 960
s.render.resolution_y = 540
s.render.resolution_percentage = 100
s.render.fps = 24
s.frame_end = 192
s.world = b.data.worlds.new("Dusk")
s.world.color = (0.08, 0.16, 0.32)
rng = np.random.default_rng(342)


def material(name, col, emit=0, metal=0):
    m = b.data.materials.new(name)
    m.use_nodes = True
    bs = m.node_tree.nodes.get("Principled BSDF")
    bs.inputs[0].default_value = (*col, 1)
    bs.inputs["Metallic"].default_value = metal
    bs.inputs["Emission Color"].default_value = (*col, 1)
    bs.inputs["Emission Strength"].default_value = emit
    bs.inputs["Roughness"].default_value = 0.29
    return m


ink = material("Indigo", (0.012, 0.034, 0.075))
silk = material("Ochre", (0.64, 0.115, 0.016))
gold = material("Brass", (0.78, 0.39, 0.051), 0.15, 0.82)
rock = material("Basalt", (0.019, 0.031, 0.057))
fire = material("Arc", (1, 0.41, 0.063), 22)
ice = material("Ice", (0.12, 0.74, 1), 4)


def mesh(name, geo, m):
    v, f = geo[:2]
    a = b.data.meshes.new(name)
    a.from_pydata(v.tolist(), [], list(f))
    a.update()
    o = b.data.objects.new(name, a)
    s.collection.objects.link(o)
    a.materials.append(m)
    return o


def key(o, k, f, value):
    setattr(o, k, value)
    o.keyframe_insert(data_path=k, frame=f)


def ball(p, scale, m):
    b.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, location=p)
    o = b.context.object
    o.scale = scale
    o.data.materials.append(m)
    return o


def tube(name, pts, width, m):
    return mesh(name, sweep(path(pts, 24), width, width), m)


def light(p, col, power, size):
    b.ops.object.light_add(type="POINT", location=p)
    lamp_data = b.context.object.data
    lamp_data.color = col
    lamp_data.energy = power
    lamp_data.shadow_soft_size = size
    return lamp_data


b.ops.mesh.primitive_plane_add(size=500, location=(0, 0, -0.48))
b.context.object.data.materials.append(material("Lake", (0.032, 0.097, 0.175), 0, 0.72))
for j in range(4):
    m = material("Mist", (0.025 + 0.026 * j, 0.074 + 0.042 * j, 0.13 + 0.077 * j), 0.52)
    x = np.linspace(-55, 55, 650)
    z = (
        1
        + 1.1 * j
        + np.abs(x) * 0.11
        + sum(
            rng.uniform(0.18, 1.3) * np.sin(x * k + rng.uniform(0, 6))
            for k in [0.3, 0.54, 1.1, 2.6, 5.7]
        )
        + rng.normal(0, 0.16, len(x))
    )
    mesh(
        "Ridge",
        sheet(
            np.stack(
                [
                    np.stack([x, x * 0 + 12 + j * 9, x * 0 - 1], 1),
                    np.stack([x, x * 0 + 12 + j * 9, z], 1),
                ],
                1,
            )
        ),
        m,
    )
for i in range(56):
    a = rng.uniform(0, 6.28)
    r = rng.uniform(2, 16)
    b.ops.mesh.primitive_ico_sphere_add(
        subdivisions=1, location=(r * cos(a), r * sin(a), -0.54)
    )
    o = b.context.object
    o.scale = (0.56, 0.47, rng.uniform(0.14, 0.65))
    o.data.materials.append(rock)
ball((0, 0, -0.35), (1.58, 1.21, 0.42), rock)


def garment(name, rings, m):
    a = np.arange(48) * pi / 24
    return mesh(
        name,
        loft(
            np.array(
                [
                    np.stack(
                        [w * np.cos(a), w * 0.74 * np.sin(a), z + fold * np.sin(7 * a)],
                        1,
                    )
                    for z, w, fold in rings
                ]
            ),
            True,
        ),
        m,
    )


garment(
    "Mantle",
    [
        (0.11, 0.51, 0.048),
        (0.42, 0.39, 0.012),
        (1, 0.177, 0),
        (1.42, 0.29, 0),
        (1.56, 0.12, 0),
    ],
    ink,
)
garment("Belt", [(0.95, 0.202, 0), (1.03, 0.196, 0)], gold)
ball((0, 0, 1.71), (0.166, 0.175, 0.221), ink)
ball((0, 0, 1.929), (0.099, 0.103, 0.09), ink)
garment("Collar", [(1.44, 0.267, 0), (1.57, 0.171, 0)], silk)
for sign in [-1, 1]:
    o = tube(
        "Sleeve",
        [(0, 0, 0), (0.12 * sign, 0, -0.31), (0.18 * sign, 0.13, -0.61)],
        np.linspace(0.112, 0.163, 24),
        ink,
    )
    o.location = (0.195 * sign, 0, 1.39)
    hand = ball((0, 0, 0), (0.05, 0.07, 0.099), gold)
    hand.parent = o
    hand.location = (0.18 * sign, 0.14, -0.65)
    for f, a in [
        (1, 0.06),
        (37, 0.14),
        (75, 1.84),
        (92, 1.65),
        (100, 2.1),
        (137, 1.91),
        (192, 0.32),
    ]:
        key(o, "rotation_euler", f, (0.12, -sign * a * (1 if sign == 1 else 0.29), 0))
u, v = np.mgrid[0:1:40j, -1:1:4j]


def cloth(t):
    return np.stack(
        [
            -1.78 * u,
            -0.18 - 0.16 * u + 0.15 * u * np.sin(8 * u - t),
            1.51 - 0.49 * u + 0.17 * u * np.sin(u * 10 - t) + 0.069 * v,
        ],
        2,
    )


o = mesh("Streamer", sheet(cloth(0)), silk)
o.shape_key_add(name="Basis")
for i in range(1, 26):
    k = o.shape_key_add(name=str(i))
    k.data.foreach_set("co", cloth(i * 1.1).astype("f").ravel())
    for j in [-1, 0, 1]:
        key(k, "value", 1 + 8 * (i + j), float(j == 0))


def ease(t):
    return 0.5 - 0.5 * cos(pi * min(1, max(0, t)))


def node(i, f):
    t = ease((f - 25) / 60)
    a = i * pi / 6 + 0.012 * f + 0.44 * ease((f - 95) / 24)
    r = (0.62 + 1.62 * t) * (1 - 0.68 * ease((f - 139) / 48))
    return np.array(
        [r * cos(a), 1.9 + 0.5 * sin(a * 3 + f * 0.024), 0.43 + 2.74 * t + r * sin(a)]
    )


for i in range(12):
    o = mesh(
        "Prism",
        loft(
            np.array(
                [
                    [[w * cos(a), w * sin(a), z] for a in np.arange(5) * 2 * pi / 5]
                    for w, z in [(0.004, -0.32), (0.123, 0), (0.004, 0.32)]
                ]
            ),
            True,
        ),
        gold,
    )
    core = ball((0, 0, 0), (0.065, 0.065, 0.218), ice)
    core.parent = o
    core.location = (0, -0.08, 0)
    for f in range(1, 195, 3):
        key(o, "location", f, node(i, f))
        key(
            o,
            "rotation_euler",
            f,
            (
                0,
                pi / 2 - i * pi / 6 - 0.012 * f - 0.44 * ease((f - 95) / 24),
                0.031 * f,
            ),
        )
        key(
            o,
            "scale",
            f,
            [0.001 + ease((f - 13 - i * 2) / 26) * (1 - ease((f - 151) / 40))] * 3,
        )


def bolt(a, c, first, last, w):
    p = np.linspace(a, c, 25)
    p = perturb(
        p[None],
        (0.099, 0.12),
        [2, 5, 9],
        int(rng.integers(99999)),
        np.sin(np.linspace(0, pi, 25)),
    )[0]
    o = mesh("Pulse", sweep(p - a, w, w), fire)
    o.location = a
    for f, val in [(first - 1, True), (first, False), (last, True)]:
        key(o, "hide_render", f, val)


for f in range(64, 149, 3):
    for i in range(12):
        if f > 96 or rng.random() < 0.24:
            bolt(node(i, f + 1), node(i + 1, f + 1), f, f + 3, 0.008)
        if 100 <= f < 133 and i % 3 == 0:
            bolt(node(i, f + 1), np.array([0, 1.9, 3.17]), f, f + 3, 0.014)
    if 104 <= f < 130:
        bolt(
            np.array([0.0, 1.9, 3.17]),
            np.array([rng.normal(), 2.0, 9.0]),
            f,
            f + 3,
            0.034,
        )
orb = ball((0, 1.9, 3.17), (0.01,) * 3, fire)
lamp_data = light((0, 1, 2.9), (1, 0.36, 0.055), 0, 1.1)
for f, r in [
    (1, 0.001),
    (61, 0.001),
    (93, 0.12),
    (99, 0.06),
    (105, 0.69),
    (110, 0.28),
    (120, 0.38),
    (135, 0.08),
    (152, 0.001),
]:
    key(orb, "scale", f, [r] * 3)
    key(lamp_data, "energy", f, r * 1750)
light((-2, -2, 3), (0.36, 0.61, 1), 175, 1.4)
light((1, 2, 3), (0.18, 0.65, 1), 235, 0.65)
for i in range(180):
    a = rng.uniform(0, 2 * pi)
    r = rng.uniform(0.9, 3.1)
    o = ball((0, 0, 0), [rng.uniform(0.003, 0.015)] * 3, gold if i % 3 else ice)
    for f in [1, 70, 130, 192]:
        key(
            o,
            "location",
            f,
            (
                r * cos(a + f * 0.011),
                r * sin(a + f * 0.011),
                i % 23 * 0.16 - 1 + f * 0.013,
            ),
        )
b.ops.object.camera_add()
c = s.camera = b.context.object
c.data.lens = 44
for f, p, z in [
    (1, (-2.3, -4.3, 1.68), 1.36),
    (55, (-1.3, -6.4, 1.23), 1.96),
    (99, (0, -10.8, 0.92), 2.66),
    (117, (0.48, -10, 1.02), 2.7),
    (152, (1.64, -8.8, 1.33), 2.45),
    (192, (2.6, -7.1, 1.55), 2.12),
]:
    key(c, "location", f, p)
    key(
        c,
        "rotation_euler",
        f,
        (Vector((0, 1, z)) - Vector(p)).to_track_quat("-Z", "Y").to_euler(),
    )
s.render.filepath = "//frames/"
s.frame_set(1)
b.ops.wm.save_as_mainfile(filepath=str(out / "Storm.blend"), compress=True)
b.ops.render.render(animation=True)
