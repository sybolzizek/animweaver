import sys
from pathlib import Path
import numpy as np
import bpy as b
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from itertools import combinations

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.surface_panels import grid
from operators.surface_stack import Stack
from operators import surface_fields as sf
from operators.finish import finish

out = Path(sys.argv[-1]).resolve()
out.mkdir()
s = b.context.scene
b.ops.wm.read_factory_settings(use_empty=True)
s = b.context.scene


def material(name, lo, hi, metal, rough):
    return finish(name, [(0.21, lo), (0.76, hi)], rough, 8, 190, 0.00065, metal)


red = material(
    "Oxblood", (0.022, 0.0017, 0.002), (0.285, 0.018, 0.009), 0.51, (0.22, 0.36)
)
black = material(
    "Blackened silver", (0.006, 0.007, 0.011), (0.052, 0.065, 0.078), 0.78, (0.26, 0.42)
)
leather = material(
    "Lining", (0.009, 0.004, 0.002), (0.075, 0.024, 0.008), 0.04, (0.51, 0.72)
)
gold = material(
    "Vermeil", (0.29, 0.107, 0.023), (0.83, 0.485, 0.145), 0.93, (0.22, 0.37)
)
for m in (red, black):
    sf.layer(m, "aw_etch", color=(0.008, 0.004, 0.003), roughness=0.42, metallic=0.34)
    sf.layer(m, "aw_gilt", color=(0.78, 0.421, 0.124), roughness=0.266, metallic=0.93)
sin, cos = np.sin, np.cos
uv, f = grid(np.arange(337), np.linspace(-2.87, 2.87, 257))
u, a, _ = uv.T
x = (
    (u - 168) / 101
    + 0.135 * sin(4 * a + 0.27) * np.sin(np.pi * u / 336) ** 2
    + 0.05 * cos(8 * a) * np.sin(np.pi * u / 336) ** 2
)
r = 0.744 + 0.093 * x + 0.024 * cos(4 * a)
d = np.c_[0 * x, sin(a), cos(a)]
p = np.c_[x, r * sin(a), r * cos(a)]
stack = Stack(p, f, d)
keys = []
trees = [[], []]


def panel(name, mask, h, material, lines=0, etch=0, base=False):
    layer = stack.add(
        mask,
        h,
        clearance=0 if base else 0.003,
        slope=None if base else 0.49,
        max_gap=0.09,
    )
    ids = layer.indices
    t = layer.faces
    m = b.data.meshes.new(name)
    m.from_pydata(layer.points.tolist(), [], t.tolist())
    m.update()
    ob = b.data.objects.new(name, m)
    s.collection.objects.link(ob)
    for mat in (material, leather, leather if base else gold):
        m.materials.append(mat)
    m.polygons.foreach_set("material_index", layer.groups.astype("i"))
    m.polygons.foreach_set("use_smooth", layer.groups != 2)

    def val(c):
        return np.tile(np.broadcast_to(c, u.shape)[ids], 2)

    sf.publish(ob, dict(gilt=val(lines), etch=val(etch), gap=np.tile(layer.gap, 2)))
    before = layer.points.copy()
    if not base:
        before -= np.tile((layer.inner - 0.041)[:, None] * d[ids], (2, 1))
        ob.shape_key_add(name="Assembled", from_mix=False)
        key = ob.shape_key_add(name="Unfitted", from_mix=False)
        key.data.foreach_set("co", before.astype("f").ravel())
        keys.append(key)
        print(
            name,
            "gap",
            layer.gap.min(),
            layer.gap.max(),
            "seated",
            np.mean(layer.gap < 0.00301),
            flush=True,
        )
    for index, q in enumerate([before, layer.points]):
        trees[index].append(
            BVHTree.FromPolygons(q.tolist(), t.tolist(), all_triangles=True)
        )


panel("Lining", np.ones(len(f), bool), 0.046, leather, base=True)
avg = u[f].mean(1)


def stripe(v, w):
    return np.exp(-((v / w) ** 2))


for k in range(7):
    start = 8 + 43 * k
    width = 61
    t = u - start
    mask = (avg > start) & (avg < start + width)
    side = 2.87 - abs(a)
    mask &= side[f].mean(1) > 0.079
    q = t - 21
    w = cos(24 * a)
    bead = stripe(q - 7, 2.6) * np.exp(-7 * (1 - w))
    rail = (
        stripe(q - 1, 1.45)
        + stripe(q - 13, 1.1)
        + stripe(t - 3, 1.6)
        + stripe(t - 58, 1.6)
    )
    wave = stripe(q - 7 - 3.7 * sin(12 * a), 1.0) + stripe(
        q - 7 + 3.7 * sin(12 * a), 1.0
    )
    leaf = np.exp(-(((q - 22) / 7) ** 2) - 4 * (1 + cos(12 * a)))
    line = np.clip(rail + bead + wave + stripe(side - 0.15, 0.021) + 0.79 * leaf, 0, 1)
    etch = np.clip(
        stripe(q - 7, 5.8) + 0.63 * stripe(q - 21 - 4 * cos(12 * a), 1.8), 0, 1
    )
    h = 0.036 + 0.014 * rail + 0.021 * bead + 0.014 * leaf + 0.006 * wave
    panel("Plate %02d" % k, mask, h, red if k not in [0, 6] else black, line, etch)
for k in [0, 1]:
    t = u if k == 0 else 336 - u
    z = t[f].mean(1)
    mask = (z > 1) & (z < 25)
    rope = cos(54 * a + 0.65 * t)
    line = np.clip(
        stripe(t - 4, 2) + stripe(t - 22, 1.7) + stripe(t - 13, 6) * (0.5 + 0.5 * rope),
        0,
        1,
    )
    panel("Binding %d" % k, mask, 0.048 + 0.021 * line, black, line)
for tree in trees:
    print(
        "overlap pairs",
        [
            (i, j)
            for i, j in combinations(range(len(tree)), 2)
            if tree[i].overlap(tree[j])
        ],
        flush=True,
    )
b.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -1.118))
b.context.object.data.materials.append(
    material("Backdrop", (0.008, 0.01, 0.013), (0.025, 0.028, 0.032), 0, (0.65, 0.9))
)
s.world = b.data.worlds.new("Studio")
s.world.color = (0.19, 0.208, 0.23)


def aim(o, at=(0, 0, 0)):
    o.rotation_euler = (Vector(at) - o.location).to_track_quat("-Z", "Y").to_euler()


for loc, power, size, col in [
    ((-3, -4, 4), 450, 2.8, (1, 0.84, 0.69)),
    ((2, 2, 3), 470, 2.1, (0.69, 0.83, 1)),
    ((4, -2, 1), 125, 2, (1, 0.64, 0.32)),
    ((-3, 2, 1), 160, 1.5, (1, 0.51, 0.22)),
]:
    b.ops.object.light_add(type="AREA", location=loc)
    o = b.context.object
    aim(o)
    o.data.energy = power
    o.data.size = size
    o.data.color = col
b.ops.object.camera_add(location=(4, -8, 4.5))
s.camera = b.context.object
aim(s.camera)
s.camera.data.type = "ORTHO"
s.camera.data.ortho_scale = 4.5
s.render.engine = "CYCLES"
s.cycles.samples = 22
s.cycles.use_denoising = True
prefs = b.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "OPTIX"
if any(dev.use for dev in prefs.devices):
    s.cycles.device = "GPU"
s.render.resolution_x = 1500
s.render.resolution_y = 1080
s.render.resolution_percentage = 100
for name in ["full", "raw", "fit"]:
    if name == "raw":
        s.camera.location = (-5, -3.5, 2.9)
        aim(s.camera, (0.06, -0.68, 0.53))
        s.camera.data.ortho_scale = 1.74
    for key in keys:
        key.value = float(name == "raw")
    s.render.filepath = str(out / (name + ".png"))
    if name == "full":
        b.ops.wm.save_as_mainfile(filepath=str(out / "Bracer.blend"), compress=True)
    b.ops.render.render(write_still=True)
