import sys
from pathlib import Path
import bpy as b
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators import surface_fields as sf, surface_relief as sr
from operators.surface_transport import Surface
from operators.finish import finish

out = Path(sys.argv[-1]).resolve()
out.mkdir()
b.ops.wm.read_factory_settings(use_empty=True)
s = b.context.scene
N = 641
x, y = np.meshgrid(np.linspace(-1, 1, N), np.linspace(-1, 1, N))
x = x.ravel()
y = y.ravel()
i = np.arange(N * N).reshape(N, N)[:-1, :-1].ravel()
faces = np.vstack([np.c_[i, i + 1, i + N], np.c_[i + 1, i + N + 1, i + N]]).astype("i")
rng = np.random.default_rng(82)


def noise(n):
    a = rng.normal(size=(n + 1, n + 1))
    u, v = (x + 1) * 0.49999 * n, (y + 1) * 0.49999 * n
    j, k = u.astype(int), v.astype(int)
    t, w = R(u - j, 0, 1), R(v - k, 0, 1)
    return (a[j, k] * (1 - t) + a[j + 1, k] * t) * (1 - w) + (
        a[j, k + 1] * (1 - t) + a[j + 1, k + 1] * t
    ) * w


R = sf.field_range
r = np.hypot(x, y)
a = np.arctan2(y, x)
edge = 1 - np.maximum(abs(x), abs(y))


def ring(d, w):
    return R(abs(d), w, 0)


z = 0.18 + 0.024 * R(edge, 0, 0.032) + 0.013 * ring(edge - 0.065, 0.024)
z += (
    0.021 * ring(r - 0.885, 0.027)
    + 0.018 * ring(r - 0.725, 0.019)
    - 0.013 * ring(r - 0.85, 0.012)
)
z += 0.018 * ring(r - 0.24, 0.025) + 0.07 * np.sqrt(np.maximum(0, 1 - (r / 0.19) ** 2))
for n, rot, rad, h in [(8, np.pi / 8, 0.48, 0.048), (8, 0, 0.696, 0.082)]:
    t = (a + rot + np.pi / n) % (2 * np.pi / n) - np.pi / n
    facet = 1 - abs(r * np.sin(t)) / 0.105 - r * np.cos(t) / rad
    z += h * np.maximum(0, facet)
tick = (
    R(np.cos(80 * a), 0.69, 0.99)
    * R(r, 0.75, 0.762)
    * R(r, 0.814 + 0.024 * np.cos(16 * a), 0.8 + 0.024 * np.cos(16 * a))
)
z += tick * 0.009
d = np.hypot(abs(x) - 0.764, abs(y) - 0.764)
z += 0.026 * ring(d - 0.082, 0.018) + 0.025 * ring(d, 0.06)
gold = np.maximum.reduce(
    [
        ring(r - 0.887, 0.014),
        ring(r - 0.237, 0.01),
        ring(d - 0.083, 0.011),
        tick,
        ring(edge - 0.064, 0.009),
        ring(r - 0.721, 0.008),
    ]
)
p = np.c_[x, y, z]
me = b.data.meshes.new("Dial")
me.vertices.add(len(p))
me.vertices.foreach_set("co", p.astype("f").ravel())
me.loops.add(faces.size)
me.loops.foreach_set("vertex_index", faces.ravel())
me.polygons.add(len(faces))
me.polygons.foreach_set("loop_start", np.arange(len(faces), dtype="i") * 3)
me.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
me.update(calc_edges=True)
ob = b.data.objects.new("Wind rose", me)
s.collection.objects.link(ob)
net = Surface(p, faces)
coarse = noise(7)
grain = noise(60) + 0.62 * noise(145) + 0.34 * noise(316)
wear = (
    0.66 * coarse
    + 0.44 * noise(22)
    + grain * 0.48
    + 0.54 * R(edge, 0.17, 0.02)
    + 0.26 * gold
)
crack = np.zeros_like(x)
for t, l in [(0.47, 0.48), (2.21, 0.88), (4.38, 0.61), (5.85, 0.76)]:
    u = x * np.cos(t) + y * np.sin(t)
    v = y * np.cos(t) - x * np.sin(t)
    crack = np.maximum(
        crack, ring(v + 0.024 * noise(16) + 0.005 * grain, 0.009) * R(u, l, l + 0.09)
    )
chip = R(wear, 0.96, 1.68)
loss = (
    chip * (0.012 + 0.017 * R(wear, 1.35, 2.3))
    + 0.021 * crack
    + 0.0017 * R(grain, -1, 1)
) * R(edge, 0, 0.014)
flow = net.runoff(net.area * chip, height=z - loss + 0.08 * y, retention=6)
sed = net.diffuse(flow["pooled"] + 0.5 * flow["deposit"], 22) / net.area
scale = np.percentile(sed, 99.65)
dust = R(sed, 0, scale)
gain = 0.012 * dust * R(edge, 0.002, 0.027) * (0.65 + 0.35 * R(grain, -1, 1))
key, results = sr.shape(ob, loss=loss, gain=gain, direction=(0, 0, 1))
sf.publish(ob, dict(gold=gold, exposed=np.maximum(chip, crack), lime=dust, **results))
print("relief", results["offset"].min(), results["offset"].max(), flush=True)
m = finish(
    "Midnight serpentinite",
    [(0.21, (0.008, 0.021, 0.023)), (0.8, (0.065, 0.165, 0.146))],
    (0.29, 0.5),
    5,
    210,
    0.0018,
)
sf.layer(m, "aw_gold", color=(0.72, 0.395, 0.107), roughness=0.31, metallic=0.91)
sf.layer(m, "aw_exposed", color=(0.135, 0.11, 0.076), roughness=0.85, metallic=0.03)
sf.layer(m, "aw_lime", color=(0.57, 0.465, 0.31), roughness=0.9, metallic=0, scale=66)
me.materials.append(m)
b.ops.mesh.primitive_cube_add(location=(0, 0, 0.09))
base = b.context.object
base.dimensions = (2, 2, 0.181)
b.ops.object.transform_apply(location=False, rotation=False, scale=True)
base.data.materials.append(
    finish(
        "Edge",
        [(0.23, (0.014, 0.035, 0.034)), (0.72, (0.052, 0.092, 0.081))],
        (0.46, 0.72),
        12,
        158,
        0.004,
    )
)
b.ops.mesh.primitive_plane_add(size=100)
b.context.object.data.materials.append(
    finish(
        "Ground",
        [(0.2, (0.012, 0.013, 0.018)), (0.82, (0.038, 0.031, 0.03))],
        (0.6, 0.88),
        6,
        120,
        0.004,
    )
)
s.world = b.data.worlds.new("Dark")
s.world.color = (0.12, 0.13, 0.16)


def aim(o, at=(0, 0, 0.16)):
    o.rotation_euler = (Vector(at) - o.location).to_track_quat("-Z", "Y").to_euler()


for loc, power, size, col in [
    ((-2, 1.5, 1.1), 225, 1.12, (1, 0.77, 0.48)),
    ((1, 2, 3), 95, 2, (0.62, 0.79, 1)),
    ((0, -3, 3), 74, 3, (1, 0.94, 0.84)),
]:
    b.ops.object.light_add(type="AREA", location=loc)
    o = b.context.object
    aim(o)
    o.data.energy = power
    o.data.size = size
    o.data.color = col
b.ops.object.camera_add(location=(1, -3.5, 5))
s.camera = b.context.object
aim(s.camera)
s.camera.data.type = "ORTHO"
s.camera.data.ortho_scale = 2.77
s.render.engine = "CYCLES"
s.cycles.samples = 18
s.cycles.use_denoising = True
prefs = b.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "OPTIX"
if any(dev.use for dev in prefs.devices):
    s.cycles.device = "GPU"
s.render.resolution_x = 1440
s.render.resolution_y = 1280
s.render.resolution_percentage = 100
for close in [False, True]:
    if close:
        s.camera.location = (0.6, -2, 1.55)
        aim(s.camera, (0.16, -0.54, 0.216))
        s.camera.data.ortho_scale = 0.98
    for state in [0, 1]:
        key.value = state
        s.render.filepath = str(
            out / (("detail" if close else "dial") + str(state) + ".png")
        )
        if state and not close:
            b.ops.wm.save_as_mainfile(filepath=str(out / "Dial.blend"), compress=True)
        b.ops.render.render(write_still=True)
