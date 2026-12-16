"""Static character study, units approximately one head. Run inside Blender."""

import bpy as b
import numpy as np
from mathutils import Vector
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.freeform import profile, path, sweep, loft, sheet, frame

out = Path(sys.argv[-1]).resolve()
out.mkdir()
b.ops.wm.read_factory_settings(use_empty=True)
s = b.context.scene
sin, cos, pi = np.sin, np.cos, np.pi
rng = np.random.default_rng(119)


def mat(name, c, rough=0.46, metal=0, fabric=0):
    m = b.data.materials.new(name)
    m.use_nodes = True
    bs = m.node_tree.nodes.get("Principled BSDF")
    bs.inputs[0].default_value = (*c, 1)
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Metallic"].default_value = metal
    if fabric:
        bs.inputs["Sheen Weight"].default_value = 0.17
        noise = m.node_tree.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = fabric
        bump = m.node_tree.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.16
        bump.inputs["Distance"].default_value = 0.006
        m.node_tree.links.new(noise.outputs[0], bump.inputs["Height"])
        m.node_tree.links.new(bump.outputs[0], bs.inputs["Normal"])
    return m


skin = mat("Porcelain", (0.65, 0.355, 0.233), 0.52)
skin.node_tree.nodes.get("Principled BSDF").inputs[
    "Subsurface Weight"
].default_value = 0.065
lip = mat("Vermilion", (0.45, 0.131, 0.095))
shade = mat("Warm shadow", (0.24, 0.064, 0.042))
ink = mat("Ink", (0.008, 0.005, 0.009))
white = mat("Sclera", (0.65, 0.57, 0.47), 0.29)
iris = mat("Amber", (0.115, 0.044, 0.012), 0.24)
hair = mat("Raven", (0.009, 0.009, 0.018), 0.37)
shine = mat("Midnight", (0.026, 0.023, 0.039), 0.34)
gold = mat("Antique gold", (0.85, 0.46, 0.122), 0.28, 0.82)
jade = mat("Jade", (0.052, 0.55, 0.36), 0.21, 0.26)
dark = mat("Deep ocean", (0.009, 0.029, 0.054), 0.45, 0, 180)
teal = mat("Kingfisher", (0.018, 0.147, 0.154), 0.41, 0, 240)
pale = mat("Ivory", (0.73, 0.62, 0.434), 0.45, 0, 160)
black = mat("Leather", (0.024, 0.012, 0.012))


def group(name):
    global collection
    collection = b.data.collections.new(name)
    s.collection.children.link(collection)


def mesh(name, geo, m):
    v, f = geo[:2]
    me = b.data.meshes.new(name)
    me.from_pydata(v.tolist(), [], list(f))
    me.update()
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    o = b.data.objects.new(name, me)
    collection.objects.link(o)
    me.materials.append(m)
    return o


def ell(p, r, m, name="Oval"):
    a = np.linspace(-pi / 2 + 0.001, pi / 2 - 0.001, 26)[:, None]
    t = np.arange(44) * 2 * pi / 44
    return mesh(
        name,
        loft(
            p + np.stack([cos(a) * cos(t), cos(a) * sin(t), sin(a) + 0 * t], -1) * r,
            True,
        ),
        m,
    )


def cord(pts, r, m, name="Trim", d=None, axis=None):
    p = path(pts, 40)

    def size(k):
        return (
            k
            if np.ndim(k) == 0
            else np.interp(np.linspace(0, 1, len(p)), np.linspace(0, 1, len(k)), k)
        )

    return mesh(name, sweep(p, size(r), size(r if d is None else d), axis), m)


def body(rows, m, name, fold=0, cx=0):
    z = np.linspace(rows[0][0], rows[-1][0], 64)
    w, h, y = profile(rows, z).T[:, :, None]
    a = np.arange(144) * pi / 72
    f = 1 + fold * (0.6 * sin(13 * a + z[:, None]) + 0.4 * cos(19 * a - 2 * z[:, None]))
    return mesh(
        name,
        loft(
            np.stack([cx + w * f * sin(a), y - h * f * cos(a), z[:, None] + 0 * a], 2),
            True,
        ),
        m,
    )


from operators.freeform import offset_sheet, sample_sheet, pleat

group("Tailoring")
wool = mat("Petrol silk", (0.013, 0.099, 0.098), 0.69, 0, 310)
border = mat("Marine brocade", (0.007, 0.023, 0.039), 0.61, 0, 300)
thread = mat("Champagne", (0.65, 0.386, 0.123), 0.43, 0.59)
linen = mat("Flax", (0.55, 0.44, 0.31), 0.74, 0, 260)
stand = mat("Soot", (0.015, 0.014, 0.013), 0.74)


def fabric(name, g, m, thick=0.009):
    o = mesh(name, sheet(g), m)
    mod = o.modifiers.new("Lining", "SOLIDIFY")
    mod.thickness = thick
    mod.offset = -1
    bevel = o.modifiers.new("Bound edges", "BEVEL")
    bevel.width = thick * 0.32
    bevel.segments = 3
    return o


def embroidery(grid, steps=32):
    q = offset_sheet(grid, 0.002)
    for f in [0.035, 0.13, 0.88, 0.955]:
        uv = np.stack([np.full(160, f), np.linspace(0, 1, 160)], 1)
        mesh("Piping", sweep(sample_sheet(q, uv), 0.0028, 0.0028), thread)
    for k in range(steps):
        a = np.linspace(0, 2 * pi, 25)
        uv = np.stack(
            [0.5 + 0.29 * np.cos(a) ** 3, (k + 0.5 + 0.48 * np.sin(a) ** 3) / steps], 1
        )
        pts = sample_sheet(q, uv)
        mesh("Knot", sweep(pts, 0.00185, 0.00185), thread)


body(
    [
        [-0.8, 0.49, 0.315, 0],
        [0.3, 0.49, 0.32, 0],
        [1.13, 0.701, 0.367, 0],
        [1.52, 0.688, 0.29, 0],
        [1.72, 0.281, 0.221, 0],
        [1.88, 0.223, 0.213, 0.021],
        [1.99, 0.214, 0.2, 0.021],
    ],
    stand,
    "Dress form",
)
body([[1.981, 0.215, 0.201, 0.021], [1.992, 0.216, 0.201, 0.021]], thread, "Cap")


def coat(inner):
    u, z = np.mgrid[0:1:241j, -0.69:1.84:177j]
    r, h, theta = np.moveaxis(
        profile(
            [
                [-0.69, 0.698, 0.452, -1.25],
                [0, 0.555, 0.377, -0.89],
                [0.25, 0.559, 0.376, -0.71],
                [0.64, 0.658, 0.429, -0.37],
                [1.16, 0.779, 0.455, 0.067],
                [1.43, 0.837, 0.396, 0.316],
                [1.55, 0.797, 0.359, 0.465],
                [1.679, 0.484, 0.319, 0.851],
                [1.77, 0.316, 0.289, 1.133],
                [1.84, 0.298, 0.28, 1.28],
            ],
            z,
        ),
        -1,
        0,
    )
    if inner:
        theta -= 0.37
        r *= 0.94
        h *= 0.945
    a = theta + (2 * pi - 2 * theta) * u
    overlap = 0.045 * np.clip(-theta * 4, 0, 1) * np.exp(-u * 9)
    amp = (
        0.037
        * np.clip((1.61 - z) * 2, 0, 1)
        * (0.25 + 0.75 * sin(pi * (z + 0.66)) ** 2)
    )
    shift = amp * (sin(12 * a + 3 * z + sin(5 * a - z)) + 0.39 * sin(19 * a - 6 * z))
    shift *= sin(pi * u) ** 0.48
    g = np.stack(
        [(r + shift + overlap) * sin(a), -(h + shift + overlap) * cos(a), z], 2
    )
    fabric("Underlap" if inner else "Wrap", g, linen if inner else wool)
    if inner:
        return
    for side in [0, 1]:
        t, v = np.mgrid[0:1:13j, 0:1:171j]
        width = 0.032 + 0.019 * np.clip((v - 0.86) * 8, 0, 1)
        uv = np.stack([t * width if not side else 1 - (1 - t) * width, v], 2)
        strip = sample_sheet(offset_sheet(g, 0.013), uv)
        fabric("Facing", strip, border, 0.012)
        embroidery(strip, 28)


coat(True)
coat(False)
for sign in [-1, 1]:
    a, t = np.mgrid[0 : 2 * pi : 141j, 0:1:127j]
    xx, zz, w, h = np.moveaxis(
        profile(
            [
                [0, 0.412, 1.418, 0.197, 0.132],
                [0.14, 0.755, 1.32, 0.326, 0.251],
                [0.31, 0.95, 1.071, 0.339, 0.306],
                [0.58, 1.172, 0.71, 0.393, 0.401],
                [0.8, 1.382, 0.42, 0.431, 0.525],
                [1, 1.584, 0.201, 0.46, 0.643],
            ],
            t,
        ),
        -1,
        0,
    )
    # Cross sections turn outwards as the arm descends
    tilt = 0.39 + 0.48 * t
    g = np.stack(
        [
            sign * (xx + h * sin(a) * sin(tilt)),
            -w * cos(a) - 0.298 * t * t,
            zz + h * sin(a) * cos(tilt),
        ],
        2,
    )
    if sign > 0:
        g = g[::-1].copy()
    g = pleat(
        g,
        9 * a + 3 * t + 1.42 * sin(3 * a + 5 * t),
        (0.009 + 0.044 * t) * (0.56 + 0.44 * cos(a) ** 2),
        0.5,
    )
    g = pleat(
        g,
        45 * t + 4 * sin(a + 2 * t),
        0.029 * np.exp(-(((t - 0.44) / 0.176) ** 2)) * (0.58 + 0.42 * cos(a)),
        0.47,
    )
    fabric("Sleeve", g, wool, 0.016)
    band = offset_sheet(g, 0.017)[:, -19:]
    fabric("Cuff", band, border, 0.015)
    embroidery(band.transpose(1, 0, 2)[::-1], 36)
    fabric("Inner cuff", offset_sheet(g, -0.028)[:, -14:], linen, 0.009)
body(
    [[-0.144, 0.628, 0.462, 0], [0.011, 0.615, 0.456, 0], [0.158, 0.619, 0.457, 0]],
    black,
    "Belt",
)
for z in [-0.134, -0.097, 0.118, 0.148]:
    body([[z, 0.631, 0.467, 0], [z + 0.009, 0.631, 0.467, 0]], thread, "Stitch")
for i in range(18):
    a = i * pi / 9
    ell([0.625 * sin(a), -0.464 * cos(a), 0], [0.026, 0.026, 0.026], thread)
for r, m, y in [
    (0.146, thread, -0.47),
    (0.128, border, -0.497),
    (0.099, thread, -0.517),
    (0.087, jade, -0.537),
]:
    ell([0, y, 0], [r, 0.035, r], m)
for i in range(2):
    t = np.linspace(0, 1, 45)
    cord(
        np.stack(
            [
                0.546 * t,
                -0.49 + 0.194 * t**2 - 0.077 * sin(pi * t),
                -0.04 - (0.23 + 0.063 * i) * sin(pi * t),
            ],
            1,
        ),
        0.006,
        thread,
    )
group("Studio")
s.render.engine = "CYCLES"
s.cycles.samples = 32
s.cycles.use_denoising = True
prefs = b.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "OPTIX"
s.cycles.device = "GPU" if any(d.use for d in prefs.devices) else "CPU"
s.world = b.data.worlds.new("Studio")
s.world.color = (0.039, 0.049, 0.062)
for pos, power, size, c in [
    ((-3, -3, 4), 435, 3, (1, 0.84, 0.69)),
    ((4, -3, 2), 173, 4, (0.66, 0.8, 1)),
    ((1, 3, 4), 650, 2, (0.74, 0.89, 1)),
]:
    b.ops.object.light_add(type="AREA", location=pos)
    lamp = b.context.object
    lamp.data.energy = power
    lamp.data.size = size
    lamp.data.color = c
    lamp.rotation_euler = (
        (Vector((0, 0, 1)) - lamp.location).to_track_quat("-Z", "Y").to_euler()
    )
b.ops.object.camera_add()
cam = s.camera = b.context.object
cam.data.type = "ORTHO"
s.render.resolution_percentage = 100
s.render.resolution_x = 1440
s.render.resolution_y = 1040
for name, deg, width, z in [
    ("Wrap", -19, 4.58, 0.695),
    ("Front", 0, 4.58, 0.695),
    ("Side", 74, 3.87, 0.69),
    ("Collar", 18, 1.98, 1.324),
]:
    a = np.radians(deg)
    cam.location = (14 * sin(a), -14 * cos(a), z + 2.1)
    cam.rotation_euler = (
        (Vector((0, 0, z)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    )
    cam.data.ortho_scale = width
    s.render.filepath = "//" + name + ".png"
    if name == "Wrap":
        b.ops.wm.save_as_mainfile(filepath=str(out / "Wrap.blend"), compress=True)
    b.ops.render.render(write_still=True)

