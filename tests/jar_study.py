import sys
from pathlib import Path
import bpy as b
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators import surface_fields as sf
from operators.freeform import loft, path, sweep
from operators.finish import finish


out = Path(sys.argv[-1]).resolve()
out.mkdir()
b.ops.wm.read_factory_settings(use_empty=True)
s = b.context.scene
from operators.surface_transport import Surface

glaze = finish(
    "Ivory celadon",
    [(0.24, (0.32, 0.42, 0.38)), (0.76, (0.86, 0.80, 0.62))],
    (0.18, 0.32),
    4,
    155,
    0.0009,
)
iron = finish(
    "Forged collar",
    [(0.32, (0.021, 0.017, 0.016)), (0.67, (0.19, 0.062, 0.021))],
    (0.35, 0.68),
    15,
    160,
    0.004,
    0.76,
)
brass = finish(
    "Brass pins",
    [(0.24, (0.11, 0.04, 0.008)), (0.72, (0.57, 0.26, 0.049))],
    (0.3, 0.52),
    12,
    140,
    0.002,
    0.86,
)
blue = finish(
    "Indigo rim",
    [(0.28, (0.006, 0.021, 0.041)), (0.75, (0.033, 0.121, 0.165))],
    (0.15, 0.26),
    11,
    160,
    0.001,
)


def mesh(name, p, f, m):
    me = b.data.meshes.new(name)
    me.from_pydata(p.tolist(), [], f)
    me.update()
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    ob = b.data.objects.new(name, me)
    s.collection.objects.link(ob)
    me.materials.append(m)
    return ob


def turn(name, profile, m):
    a = np.arange(192) * np.pi / 96
    return mesh(
        name,
        *loft(
            [
                np.c_[r * np.cos(a), r * np.sin(a), np.full(len(a), z)]
                for r, z in profile
            ],
            True,
        ),
        m,
    )


N = 576
a = np.arange(N) * np.pi * 2 / N
profile = path(
    [
        (0.522, 0.094),
        (0.539, 0.155),
        (0.61, 0.26),
        (0.82, 0.59),
        (0.955, 1.02),
        (0.959, 1.26),
        (0.888, 1.5),
        (0.733, 1.689),
        (0.535, 1.822),
        (0.433, 1.93),
        (0.424, 2.05),
        (0.427, 2.234),
    ],
    268,
)
rings = []
for r, z in profile:
    flute = 0.038 * np.sin(np.pi * np.clip((z - 0.12) / 1.79, 0, 1)) ** 0.72
    R = (
        r
        + flute * (0.5 + 0.5 * np.cos(24 * a + 2.9 * z)) ** 0.58
        + 0.0016 * np.sin(z * 90)
    )
    rings.append(np.c_[R * np.cos(a), R * np.sin(a), np.full(N, z)])
p, f = loft(rings)
jar = mesh("Fluted stoneware", p, f, glaze)
f = np.array(f)
tri = np.vstack((f[:, [0, 1, 2]], f[:, [0, 2, 3]]))
net = Surface(p, tri)
x, y, z = p.T
angle = np.arctan2(y, x)
radius = np.hypot(x, y)
rng = np.random.default_rng(43)
source = np.zeros_like(z)
pins = np.arange(12) * np.pi / 6 + 0.14
for t in pins:
    for off in [0, rng.uniform(-0.14, 0.14)]:
        d = np.sin((angle - t - off) / 2) * 2
        source += np.exp(-((d / rng.uniform(0.014, 0.058)) ** 2)) * rng.uniform(
            0.16, 1.35
        )
source *= np.exp(-(((z - 1.957) / 0.011) ** 2))
h = (
    z
    + 0.32 * radius
    + 0.003 * np.sin(39 * angle + z * 7)
    + 0.0017 * np.sin(x * 104 + y * 86 + z * 17)
)
absorption = 0.9 + 0.4 * np.cos(14 * z + 3 * angle) + 0.22 * np.sin(85 * x + 54 * y)
run = net.runoff(source, height=h, retention=absorption, power=8)
fine = net.diffuse(run["deposit"], 3) / net.area
wash = net.diffuse(run["deposit"], 74) / net.area
scale = np.percentile(fine, 99.65)
sf.publish(
    jar,
    dict(
        rust=1 - np.exp(-2.65 * fine / scale),
        wash=1 - np.exp(-3.1 * wash / scale),
        source=source,
        flux=run["throughput"],
    ),
)
print("balance", source.sum(), run["deposit"].sum() + run["pooled"].sum(), flush=True)
aged = glaze.copy()
aged.name = "Iron bleed"
sf.layer(aged, "aw_wash", color=(0.52, 0.242, 0.063), roughness=0.43)
sf.layer(aged, "aw_rust", color=(0.195, 0.045, 0.012), roughness=0.63, scale=39)
turn(
    "Foot",
    [
        (0.08, 0),
        (0.506, 0),
        (0.54, 0.022),
        (0.54, 0.066),
        (0.531, 0.097),
        (0.49, 0.116),
        (0.06, 0.12),
    ],
    blue,
)
turn(
    "Lip",
    [
        (0.386, 2.15),
        (0.43, 2.18),
        (0.457, 2.21),
        (0.49, 2.233),
        (0.497, 2.26),
        (0.48, 2.279),
        (0.445, 2.291),
        (0.409, 2.273),
        (0.393, 2.24),
        (0.376, 1.73),
        (0.05, 1.69),
    ],
    blue,
)
turn(
    "Iron",
    [
        (0.39, 1.95),
        (0.437, 1.95),
        (0.45, 1.961),
        (0.45, 2.119),
        (0.441, 2.131),
        (0.392, 2.131),
        (0.388, 1.97),
    ],
    iron,
)
for z0, r in [(1.967, 0.452), (2.115, 0.452), (0.062, 0.54)]:
    turn(
        "Fillet",
        [
            (r - 0.012, z0 - 0.008),
            (r, z0 - 0.008),
            (r + 0.006, z0),
            (r, z0 + 0.008),
            (r - 0.012, z0 + 0.008),
            (r - 0.012, z0 - 0.004),
        ],
        brass,
    )
for t in pins:
    b.ops.mesh.primitive_uv_sphere_add(
        segments=24,
        ring_count=14,
        radius=0.039,
        location=(0.445 * np.cos(t), 0.445 * np.sin(t), 2.042),
    )
    ob = b.context.object
    ob.data.materials.append(brass)
    ob.scale.x = 0.52
    ob.rotation_euler.z = t
    b.ops.object.shade_smooth()
for side in [-1, 1]:
    q = path(
        [
            (side * r, 0, z)
            for r, z in [
                (0.41, 2.036),
                (0.61, 2.05),
                (0.898, 1.992),
                (1.08, 1.84),
                (1.108, 1.636),
                (1.01, 1.47),
                (0.91, 1.413),
            ]
        ],
        115,
    )
    w = 0.063 + 0.04 * np.abs(np.linspace(-1, 1, len(q))) ** 6
    mesh("Ear", *sweep(q, w, w * 0.84, axis=(0, 1, 0)), blue)
base = glaze
parts = [jar]
b.ops.mesh.primitive_plane_add(size=200)
b.context.object.data.materials.append(
    finish(
        "Slate",
        [(0.2, (0.009, 0.013, 0.018)), (0.8, (0.038, 0.05, 0.062))],
        (0.54, 0.76),
        2,
        72,
        0.006,
    )
)
s.world = b.data.worlds.new("Studio")
s.world.color = (0.145, 0.167, 0.196)


def aim(o):
    o.rotation_euler = (
        (Vector((0, 0, 1.13)) - o.location).to_track_quat("-Z", "Y").to_euler()
    )


for loc, size, power, col in [
    ((-3, -3, 5), 3, 510, (1, 0.81, 0.62)),
    ((2, 2, 4), 2.5, 720, (0.56, 0.78, 1)),
    ((4, -3, 1.9), 2, 170, (1, 0.88, 0.73)),
    ((-3, 2, 2), 1.6, 220, (1, 0.51, 0.22)),
]:
    b.ops.object.light_add(type="AREA", location=loc)
    o = b.context.object
    aim(o)
    o.data.size = size
    o.data.energy = power
    o.data.color = col
b.ops.object.camera_add(location=(2.5, -10, 4.1))
s.camera = b.context.object
aim(s.camera)
s.camera.data.lens = 125
s.render.engine = "CYCLES"
s.cycles.samples = 32
s.cycles.use_denoising = True
prefs = b.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "OPTIX"
if any(d.use for d in prefs.devices):
    s.cycles.device = "GPU"
s.render.resolution_x = 1320
s.render.resolution_y = 1360
s.render.resolution_percentage = 100
base.use_fake_user = True
for m, name in [(base, "clean"), (aged, "aged")]:
    for obj in parts:
        obj.data.materials[0] = m
    s.render.filepath = str(out / (name + ".png"))
    if m == aged:
        b.ops.wm.save_as_mainfile(filepath=str(out / "Jar.blend"), compress=True)
    b.ops.render.render(write_still=True)
