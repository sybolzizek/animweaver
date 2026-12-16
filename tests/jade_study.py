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


group("01 Portrait")
head = [
    [6.55, 0.03, 0.345, 0.024],
    [6.58, 0.129, 0.397, 0.07],
    [6.65, 0.225, 0.419, 0.153],
    [6.77, 0.32, 0.412, 0.285],
    [6.93, 0.367, 0.406, 0.452],
    [7.04, 0.389, 0.411, 0.489],
    [7.21, 0.397, 0.411, 0.508],
    [7.38, 0.382, 0.394, 0.478],
    [7.54, 0.30, 0.301, 0.386],
    [7.64, 0.171, 0.172, 0.24],
    [7.681, 0.004, 0.004, 0.045],
]


def gauss(x, w):
    return np.exp(-((x / w) ** 2))


def depth(x, z):
    w, h, _ = np.moveaxis(profile(head, z), -1, 0)
    xx = abs(x)
    q = np.maximum(0, 1 - (xx / w) ** 2)
    base = h * q**0.41
    tip = 0.128 * gauss(z - 6.894, 0.053) * gauss(x, 0.058)
    bridge = 0.083 * gauss(z - 6.984, 0.123) * gauss(x, 0.049)
    wing = 0.051 * gauss(z - 6.875, 0.033) * gauss(xx - 0.057, 0.03)
    socket = 0.04 * gauss(xx - 0.166, 0.096) * gauss(z - 7.046, 0.058)
    return (
        base
        + tip
        + bridge
        + wing
        - socket
        + 0.028 * gauss(z - 7.139, 0.052) * gauss(xx - 0.156, 0.13)
        + 0.021 * gauss(z - 6.97, 0.069) * gauss(xx - 0.217, 0.08)
        + 0.019 * gauss(z - 6.76, 0.054) * gauss(x, 0.117)
        - 0.01 * gauss(z - 6.69, 0.027) * gauss(x, 0.09)
    )


z = np.linspace(6.55, 7.681, 200)[:, None]
a = np.arange(256) * pi / 128
w, h, rear = np.moveaxis(profile(head, z), -1, 0)
x = w * sin(a)
mesh(
    "Face",
    loft(
        np.stack([x, np.where(cos(a) > 0, -depth(x, z), -rear * cos(a)), z + 0 * a], 2),
        True,
    ),
    skin,
)
body(
    [[6, 0.26, 0.22, 0.052], [6.38, 0.178, 0.196, 0.071], [6.82, 0.215, 0.21, 0.072]],
    skin,
    "Neck",
)
for sign in [-1, 1]:
    ell([sign * 0.38, 0.008, 6.966], [0.076, 0.079, 0.132], skin, "Ear")
    ell([sign * 0.421, -0.047, 6.977], [0.029, 0.027, 0.076], shade)
    cord(
        [
            (sign * 0.405, -0.068, 6.91),
            (sign * 0.437, -0.064, 7.036),
            (sign * 0.401, -0.055, 7.075),
        ],
        0.013,
        skin,
    )
    ell([sign * 0.049, -depth(0.049, 6.858), 6.858], [0.019, 0.005, 0.007], shade)
    u, v = np.mgrid[0:1:52j, 0:1:14j]
    xx = sign * (0.065 + 0.218 * u)
    zz = 7.029 + 0.032 * u + sin(pi * u) ** 0.82 * (0.078 * v - 0.031)
    yy = -depth(xx, zz) - 0.006 - 0.032 * sin(pi * u) * sin(pi * v)
    mesh("Eye", sheet(np.stack([xx, yy, zz], 2)), white)
    for side in [0, -1]:
        pts = np.stack([xx[:, side], yy[:, side] - 0.004, zz[:, side]], 1)
        cord(
            pts,
            [0.002, 0.007, 0.009, 0.003] if side else [0.001, 0.003, 0.002],
            ink if side else lip,
        )
        if side:
            cord(pts + [0, -0.001, 0.022], [0.001, 0.003, 0.001], shade)
    cy = -depth(0.16, 7.045) - 0.032
    ell([sign * 0.16, cy, 7.045], [0.042, 0.012, 0.039], ink)
    ell([sign * 0.16, cy - 0.005, 7.044], [0.033, 0.011, 0.033], iris)
    ell([sign * 0.16, cy - 0.012, 7.045], [0.021, 0.006, 0.026], ink)
    ell([sign * 0.16 - 0.011, cy - 0.019, 7.058], [0.006, 0.003, 0.006], white)
    t = np.linspace(0, 1, 26)
    xx = sign * (0.064 + 0.251 * t)
    zz = 7.122 + 0.055 * t + 0.012 * sin(pi * t) - 0.024 * t**7
    cord(
        np.stack([xx, -depth(xx, zz) - 0.008, zz], 1),
        [0.006, 0.018, 0.016, 0.012, 0.001],
        ink,
        "Brow",
        0.006,
        [0, 0, 1],
    )
u, v = np.mgrid[-1:1:55j, 0:1:12j]
x = 0.132 * u
line = 6.758 + 0.006 * u**2 - 0.003 * cos(2 * pi * u)
for side in [-1, 1]:
    z = line + side * v * (1 - u * u) * (
        0.031 if side < 0 else 0.022 + 0.01 * gauss(abs(u) - 0.32, 0.19)
    )
    mesh(
        "Lips",
        sheet(
            np.stack(
                [
                    x,
                    -depth(x, z) - 0.002 - (1 - u * u) * (0.012 + 0.009 * sin(pi * v)),
                    z,
                ],
                2,
            )
        ),
        lip,
    )
cord(
    np.stack(
        [
            x[:, 0],
            -depth(x[:, 0], line[:, 0]) - 0.016 * (1 - u[:, 0] ** 2) - 0.003,
            line[:, 0],
        ],
        1,
    ),
    [0.001, 0.003, 0.001],
    shade,
)
group("02 Hair")
a = np.arange(180) * pi / 90
t = np.linspace(0, 1, 52)[:, None]
limit = np.interp(
    abs(np.angle(np.exp(1j * a))),
    [0, 0.42, 0.8, 1.15, 1.4, 1.8, pi],
    [1.13, 1.04, 1.15, 1.47, 1.67, 2.14, 2.49],
)


def scalp(a, h):
    return np.stack(
        [
            0.442 * sin(h) * sin(a),
            0.036 - 0.536 * sin(h) * cos(a),
            7.1 + 0.652 * cos(h),
        ],
        -1,
    )


mesh("Hairline", loft(scalp(a, (0.001 + t * limit)[::-1]), True), hair)


def lock(knots, width, axis):
    p = path(knots, 36)
    t = np.linspace(0, 1, len(p))
    u, v = frame(p, axis, 0.23 * sin(t * pi))
    w = width * np.interp(t, [0, 0.14, 0.44, 0.75, 1], [0.55, 1, 0.85, 0.51, 0.016])
    mesh("Lock", sweep(p, w, w * 0.38, axis, 0.23 * sin(t * pi)), hair)
    for j in range(9):
        theta = j * 2 * pi / 9
        q = p + (w[:, None] * 1.01) * (u * cos(theta) + 0.38 * v * sin(theta))
        mesh(
            "Striation",
            sweep(q, 0.0017 * (1 - 0.94 * t), 0.0017 * (1 - 0.94 * t)),
            shine if j % 3 else ink,
        )


for i in range(105):
    a = i * 2 * pi / 105
    h = np.linspace(np.interp(a, np.arange(180) * pi / 90, limit), 0.08, 36)
    q = scalp(a + 0.12 * sin(h * 2), h)
    q = (q - [0, 0.036, 7.1]) * 1.005 + [0, 0.036, 7.1]
    cord(q, [0.001, 0.007, 0.006, 0.001], shine if i % 4 == 0 else hair)
for i in range(17):
    k = (i - 8) / 8
    lock(
        [
            (0.22 * k, 0.32, 7.47),
            (0.398 * k, 0.52 - 0.22 * k * k, 7.05),
            (0.43 * k, 0.56 - 0.18 * k * k, 6.57),
            (0.46 * k, 0.56 + 0.08 * sin(i), 5.91),
            (0.54 * k + 0.095, 0.52 + 0.12 * sin(i), 5.07),
            (0.51 * k + 0.18, 0.62, 4.1 + 0.47 * cos(i * 2)),
        ],
        0.12,
        [1, 0, 0],
    )
for sign in [-1, 1]:
    for i in range(6):
        j = i * 0.021
        lock(
            [
                (sign * (0.02 + j), -0.42, 7.38 + j),
                (sign * (0.245 + j), -0.383 + j, 7.385),
                (sign * (0.389 + j * 0.36), -0.22, 7.185 + j),
                (sign * 0.445, 0.166, 7.16 + j),
                (sign * 0.256, 0.463, 7.28 + j),
                (0, 0.48, 7.6),
            ],
            0.062,
            [0, 0, 1],
        )
    for i in range(3):
        k = i * 0.026
        lock(
            [
                (sign * 0.18, -0.405, 7.41),
                (sign * (0.33 + k), -0.329, 7.19),
                (sign * (0.373 + k), -0.204, 6.86),
                (sign * (0.31 + k), -0.244, 6.43),
                (sign * (0.363 + k), -0.4, 6.02 + i * 0.14),
            ],
            0.037 - i * 0.009,
            [1, 0, 0],
        )
ell([0, 0.24, 7.725], [0.214, 0.24, 0.214], hair)
body(
    [
        [7.68, 0.235, 0.264, 0.238],
        [7.73, 0.228, 0.264, 0.238],
        [7.78, 0.214, 0.245, 0.238],
    ],
    gold,
    "Crown",
)
for i in range(7):
    a = i * 2 * pi / 7
    cord(
        [
            (0.22 * sin(a), 0.24 - 0.258 * cos(a), 7.715),
            (0.202 * sin(a), 0.24 - 0.235 * cos(a), 7.82),
            (0.178 * sin(a), 0.24 - 0.191 * cos(a), 7.932),
        ],
        [0.027, 0.044, 0.004],
        gold,
    )
ell([0, -0.027, 7.774], [0.054, 0.03, 0.079], jade)
cord([(-0.45, 0.19, 7.802), (0.47, 0.19, 7.802)], [0.002, 0.015, 0.021], gold)
ell([0.464, 0.19, 7.802], [0.043, 0.037, 0.037], jade)
group("03 Robes")
body(
    [
        [0.28, 0.94, 0.644, 0],
        [0.51, 0.913, 0.629, 0],
        [2.6, 0.667, 0.447, 0],
        [3.84, 0.555, 0.379, 0],
        [4.44, 0.462, 0.317, 0],
        [4.65, 0.451, 0.31, 0],
    ],
    dark,
    "Skirt",
    0.122,
)
body(
    [
        [4.28, 0.465, 0.339, 0],
        [4.75, 0.497, 0.35, 0],
        [5.55, 0.68, 0.409, 0],
        [5.91, 0.803, 0.343, 0],
        [6.045, 0.734, 0.297, 0],
        [6.178, 0.348, 0.237, 0.016],
        [6.213, 0.248, 0.224, 0.027],
    ],
    teal,
    "Jacket",
    0.04,
)
for sign in [-1, 1]:
    ell([sign * 0.37, -0.13, 0.17], [0.25, 0.48, 0.167], black, "Boot")
    for j, (m, z, height) in enumerate(
        [(gold, 0.344, 0.02), (teal, 0.394, 0.077), (gold, 0.51, 0.014)]
    ):
        if sign == 1:
            body([[z, 0.966, 0.669, 0], [z + height, 0.96, 0.665, 0]], m, "Hem", 0.122)

    def panel(a, t):
        width = 0.5 + 0.614 * t
        return np.stack(
            [
                sign * width * sin(a),
                -(0.392 + 0.36 * t) * cos(a) - 0.034 * sin(10 * a + 4 * t),
                4.46 - 3.82 * t + 0.25 * t * sin(2 * a),
            ],
            -1,
        )

    t, a = np.mgrid[0:1:74j, 0.21:2.73:68j]
    a = a + 0.18 * t
    o = mesh("Overrobe", sheet(panel(a, t)), teal)
    o.modifiers.new("Silk", "SOLIDIFY").thickness = 0.012
    for j in [0, 1, -1]:
        cord(panel(a[:, j], t[:, j]), 0.012 if j == 0 else 0.006, gold)
    for j in [-1, -3]:
        cord(panel(a[j], t[j]), 0.011, gold)
    for j in range(4):
        q = np.linspace(0, pi * 2, 38)
        cord(
            panel(0.56 + j * 0.135 + 0.073 * sin(q), 0.88 - 0.076 * j + 0.041 * cos(q)),
            0.008,
            gold,
        )
    # overlapping lapels
    for i, (w, m) in enumerate([(0.164, dark), (0.114, pale), (0.081, teal)]):
        pts = [
            (sign * 0.22, 0.115, 6.246),
            (sign * 0.278, -0.19, 6.12),
            (sign * 0.203, -0.376, 5.86),
            (sign * 0.022, -0.452, 5.56),
            (-sign * 0.258, -0.41, 5.16),
            (-sign * 0.392, -0.3, 4.54),
        ]
        q = np.array(pts)
        q[:, 1] -= 0.022 * i + 0.04 * (sign == 1)
        cord(q, w, m, "Collar", 0.031, [1, 0, 0])
        if i == 2:
            q[:, 1] -= 0.033
            cord(q, 0.009, gold)
    # Sleeve follows a relaxed arm with a broad hanging cuff
    r = np.linspace(0, 1, 72)
    p = path(
        [
            (sign * 0.605, 0, 5.826),
            (sign * 0.816, 0.014, 5.76),
            (sign * 0.985, 0.012, 5.42),
            (sign * 1.19, -0.059, 4.819),
            (sign * 1.364, -0.224, 4.166),
        ],
        len(r),
    )
    u, v = frame(p, [0, -1, 0])
    w = np.interp(r, [0, 0.09, 0.31, 0.63, 1], [0.248, 0.332, 0.319, 0.361, 0.432])
    a = np.arange(108) * pi / 54
    rings = p[:, None] + (
        u[:, None] * cos(a)[None, :, None] + v[:, None] * sin(a)[None, :, None]
    ) * (
        w[:, None, None]
        * (1 + 0.057 * sin(8 * a[None, :, None] + 4 * r[:, None, None]))
    )
    rings[:, :, 2] -= 0.31 * r[:, None] ** 3 * (1 + sign * sin(a))
    mesh("Sleeve", loft(rings, True), dark)
    for j in [-1, -3, -10, -12]:
        cord(
            np.vstack([rings[j], rings[j, 0]]),
            0.013 if j != -3 else 0.032,
            gold if j != -3 else teal,
        )
    for k in [0, 3, 105]:
        cord(rings[:, k], 0.009, gold)
    ell([sign * 1.36, -0.264, 4.03], [0.123, 0.144, 0.234], skin, "Palm")
    for i in range(4):
        y = -0.383 + 0.071 * i
        cord(
            [
                (sign * 1.36, y, 3.972),
                (sign * 1.34, y - 0.016, 3.815),
                (sign * 1.284, y, 3.69 + 0.035 * abs(i - 1)),
            ],
            [0.042, 0.038, 0.026],
            skin,
        )
    cord(
        [
            (sign * 1.324, -0.346, 4.086),
            (sign * 1.247, -0.414, 3.994),
            (sign * 1.243, -0.439, 3.9),
        ],
        [0.056, 0.048, 0.031],
        skin,
    )
group("04 Regalia")
body(
    [[4.287, 0.531, 0.408, 0], [4.46, 0.526, 0.41, 0], [4.606, 0.519, 0.398, 0]],
    black,
    "Sash",
)
for z in [4.28, 4.338, 4.56, 4.611]:
    body([[z, 0.539, 0.421, 0], [z + 0.016, 0.539, 0.421, 0]], gold, "Braid")
for i in range(15):
    a = 2 * pi * i / 15
    ell([0.527 * sin(a), -0.419 * cos(a), 4.457], [0.035, 0.035, 0.035], gold)
for size, m, y in [(0.155, gold, -0.44), (0.122, jade, -0.485), (0.076, gold, -0.52)]:
    ell([0, y, 4.46], [size, 0.047, size], m)
for i in range(3):
    t = np.linspace(0, 1, 40)
    cord(
        np.stack(
            [
                0.635 * t,
                -0.463 + 0.117 * t - 0.128 * sin(pi * t),
                4.45 - (0.29 + 0.079 * i) * sin(pi * t) - 0.135 * t,
            ],
            1,
        ),
        0.008,
        gold,
    )
cord(
    [(0.393, -0.402, 4.312), (0.41, -0.532, 3.953), (0.429, -0.595, 3.656)], 0.014, gold
)
ell([0.43, -0.59, 3.676], [0.08, 0.037, 0.145], jade)
for i in range(16):
    cord(
        [
            (0.43, -0.59, 3.55),
            (0.437 + 0.028 * sin(i), -0.61 + 0.022 * cos(i), 3.41),
            (
                0.489 + 0.053 * sin(i),
                -0.657 + 0.041 * cos(i),
                3 + rng.uniform(-0.04, 0.04),
            ),
        ],
        0.009,
        gold,
    )

s.render.engine = "CYCLES"
s.cycles.samples = 28
s.cycles.use_denoising = True
s.cycles.max_bounces = 5
prefs = b.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "OPTIX"
s.cycles.device = "GPU" if any(d.use for d in prefs.devices) else "CPU"
s.world = b.data.worlds.new("Studio")
s.world.color = (0.16, 0.187, 0.24)
b.ops.mesh.primitive_plane_add(size=200, location=(0, 0, 0))
b.context.object.data.materials.append(mat("Stone", (0.084, 0.106, 0.127), 0.69))
for pos, power, size, c in [
    ((-4, -5, 10), 990, 4, (1, 0.84, 0.69)),
    ((4, -4, 6), 490, 4, (0.66, 0.8, 1)),
    ((1, 3, 9), 1320, 3, (0.74, 0.89, 1)),
    ((-3, 1, 4), 390, 3, (1, 0.65, 0.35)),
]:
    b.ops.object.light_add(type="AREA", location=pos)
    l = b.context.object
    l.data.energy = power
    l.data.size = size
    l.data.color = c
    l.rotation_euler = (
        (Vector((0, 0, 5.6)) - l.location).to_track_quat("-Z", "Y").to_euler()
    )
b.ops.object.camera_add()
cam = s.camera = b.context.object
cam.data.type = "ORTHO"
s.render.resolution_percentage = 100
for name, deg, h, z, w in [
    ("Full", -19, 8.74, 3.99, 816),
    ("Front", 0, 2.46, 6.99, 960),
    ("Turn", 38, 2.46, 6.99, 960),
    ("Side", 90, 2.46, 6.99, 960),
    ("Back", 164, 8.74, 3.99, 816),
]:
    a = np.radians(deg)
    cam.location = (14 * sin(a), -14 * cos(a), z + 0.55)
    cam.rotation_euler = (
        (Vector((0, 0, z)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    )
    cam.data.ortho_scale = h
    s.render.resolution_x = w
    s.render.resolution_y = 1440 if h > 3 else 1080
    s.render.filepath = "//" + name + ".png"
    if name == "Full":
        b.ops.wm.save_as_mainfile(filepath=str(out / "Jade.blend"), compress=True)
    b.ops.render.render(write_still=True)
