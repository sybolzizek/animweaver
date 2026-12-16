from pathlib import Path
import sys
import numpy as np
import bpy as b
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.native_drape import simulate, collision_set, outward
from operators.guided_cloth import capture
from operators.surface_fields import field_range as ramp

b.ops.wm.read_factory_settings(use_empty=True)
out = Path(sys.argv[-1]).resolve()
out.mkdir(exist_ok=True)
s = b.context.scene
s.frame_start = 1
s.frame_end = 96
s.render.fps = 24
# Append the rig and rigid costume assets only. No previous simulation or render cache.
with b.data.libraries.load(str(out.parent / "gale-01/Gale.blend")) as (src, dst):
    dst.scenes = src.scenes[:1]
source = dst.scenes[0]
for ob in list(source.objects):
    if ob.name not in ["Skirt", "Sash tail", "Sleeve1", "Sleeve-1"]:
        s.collection.objects.link(ob)
s.camera = source.camera
s.world = source.world
b.data.scenes.remove(source)
s.frame_set(1)
rig = s.objects["Wayfarer"] if "Wayfarer" in s.objects else s.objects["Skeleton"]
body = s.objects["Body"]
silk = b.data.materials["Ground"]
cuff = b.data.materials["Cuff"]
red = b.data.materials["Wine"]
ground = next(
    o
    for o in s.objects
    if o.type == "MESH" and len(o.data.vertices) == 4 and o.dimensions.x > 10
)
sub = next(m for m in body.modifiers if m.type == "SUBSURF")
sub.show_viewport = False
coll = collision_set([body, ground], "Body contact", gap=0.004)
N = 96
L, pi, sin, cos = np.linspace, np.pi, np.sin, np.cos


def quad(m, n, wrap):
    a = np.arange(m * n).reshape(m, n)[:, np.arange(n + int(wrap)) % n]
    return np.stack([a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]], axis=-1).reshape(
        -1, 4
    )


def garment(name, g, wrap=True):
    m, n = g.shape[1:3]
    f = quad(m, n, wrap)
    me = b.data.meshes.new(name)
    me.from_pydata(g[0].reshape(-1, 3).tolist(), [], f.tolist())
    me.update()
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    ob = b.data.objects.new(name, me)
    s.collection.objects.link(ob)
    me.materials.append(silk if wrap else red)
    me.materials.append(cuff)
    uv = np.stack(np.meshgrid(L(0, 1, m), L(0, 1, n + int(wrap)), indexing="ij"), -1)
    loops = np.stack([uv[:-1, :-1], uv[1:, :-1], uv[1:, 1:], uv[:-1, 1:]], axis=2)
    me.uv_layers.new().data.foreach_set("uv", loops.astype("f").ravel())
    for poly in me.polygons:
        if poly.index // (n - 1 + int(wrap)) >= 0.79 * (m - 1):
            poly.material_index = 1
    capture(ob, g)
    mod = ob.modifiers.new("Finish", "SUBSURF")
    mod.levels = 1
    mod.render_levels = 1
    mod = ob.modifiers.new("Weave", "SOLIDIFY")
    mod.thickness = 0.0016
    return ob


def frame_data(o):
    ev = o.evaluated_get(b.context.evaluated_depsgraph_get())
    p = np.empty(len(ev.data.vertices) * 3, "f")
    ev.data.vertices.foreach_get("co", p)
    return p.reshape(-1, 3)


rest = np.array([v.co for v in body.data.vertices])
basefaces = [
    tuple(poly.vertices)
    for poly in body.data.polygons
    if np.max(abs(rest[list(poly.vertices), 0])) < 0.279
    and np.min(rest[list(poly.vertices), 2]) < 1.03
]
cloud = []
waists = []
arms = {1: [], -1: []}
for frame in range(1, N + 1):
    s.frame_set(frame)
    cloud.append(frame_data(body))
    waists.append(np.array(s.objects["Belt socket"].matrix_world.translation))
    for j, side in [(1, ".L"), (-1, ".R")]:
        arms[j].append(
            np.array(
                [
                    rig.pose.bones[name + side].head
                    for name in ["upperarm01", "lowerarm01", "wrist"]
                ]
            )
        )
waists = np.array(waists)
s.frame_set(1)
t, a = np.meshgrid(L(0, 1, 31), L(0, 2 * pi, 76, endpoint=False), indexing="ij")
rad = (
    0.158
    + 0.113 * ramp(t, 0, 0.26)
    + 0.14 * t
    + (0.009 + 0.016 * t) * cos(16 * a + 0.77 * t)
)
dirs = np.stack([sin(a), -cos(a), 0 * a], -1).reshape(-1, 3)
f = quad(*t.shape, True)
g = waists[:, None, None, :] + np.stack(
    [rad * sin(a), -0.828 * rad * cos(a), -0.763 * t + 0.016 * t * cos(6 * a)], -1
)


def correct_skirt(p, i):
    tree = BVHTree.FromPolygons(cloud[i].tolist(), basefaces)
    return outward(
        p.reshape(-1, 3), dirs, tree, gap=0.012, reach=0.30, faces=f, passes=1
    ).reshape(p.shape)


g[0] = correct_skirt(g[0], 0)
print("Solving skirt", flush=True)
raw = simulate(g, f, ramp(t, 0.115, 0.035), coll, quality=7, bending=0.64)
for i in range(N):
    raw[i] = correct_skirt(raw[i], i)
skirt = garment("Skirt", raw)
print("Solving sash", flush=True)
skirtcol = collision_set([skirt], "Over skirt", gap=0.004)
t, w = np.meshgrid(L(0, 1, 24), L(-1, 1, 6), indexing="ij")
tail = waists[:, None, None, :] + np.stack(
    [0.057 + 0.032 * w + 0.03 * t, -0.171 - 0.274 * np.sqrt(t), -0.612 * t], -1
)
f = quad(*t.shape, False)
s.frame_set(1)
tail = simulate(
    tail, f, ramp(t, 0.145, 0.05), skirtcol, quality=6, bending=0.27, self_gap=0.003
)
for i in range(N):
    surface = BVHTree.FromPolygons(
        raw[i].reshape(-1, 3).tolist(), quad(31, 76, True).tolist()
    )
    tail[i] = outward(
        tail[i].reshape(-1, 3),
        [0, -1, 0],
        surface,
        gap=0.013,
        reach=0.48,
        faces=f,
        passes=2,
    ).reshape(tail[i].shape)
garment("Sash tail", tail, False)
# Split hung cuffs, open on the axillary seam. Guide the top and keep the draped edges free.
for j in [1, -1]:
    print("Solving sleeve", j, flush=True)
    t, a = np.meshgrid(L(0, 1, 20), L(-2.22, 2.22, 37), indexing="ij")
    f = quad(*t.shape, False)
    guide = []
    directions = []
    for i, (sh, el, wr) in enumerate(arms[j]):
        s.frame_set(i + 1)
        M = np.array(
            s.objects["Cap" + (".L" if j == 1 else ".R")].matrix_world.to_3x3()
        )
        v = (el - sh) / np.linalg.norm(el - sh)
        w = (wr - el) / np.linalg.norm(wr - el)
        side = M[:, 0] * cos(a[:, :, None]) + M[:, 1] * sin(a[:, :, None])
        distance = 0.071 + 0.256 * t
        axis = (
            sh
            + np.minimum(distance, np.linalg.norm(el - sh))[:, :, None] * v
            + np.maximum(0, distance - np.linalg.norm(el - sh))[:, :, None] * w
        )
        r = 0.074 + 0.045 * t + 0.007 * t * cos(8 * a)
        drop = t**1.8 * (1 - cos(a)) * 0.125
        guide.append(axis + side * r[:, :, None] + drop[:, :, None] * [j * 0.12, 0, -1])
        directions.append(side.reshape(-1, 3))
    s.frame_set(1)
    guide = np.asarray(guide)
    pins = np.maximum(ramp(t, 0.32, 0.17), ramp(cos(a), 0.22, 0.79))
    data = simulate(
        guide, f, pins, coll, quality=6, gap=0.004, self_gap=0.004, bending=0.35
    )
    armfaces = [
        tuple(poly.vertices)
        for poly in body.data.polygons
        if np.mean(rest[list(poly.vertices), 0]) * j > 0.17
        and np.mean(rest[list(poly.vertices), 2]) > 0.84
    ]
    for i in range(N):
        surf = BVHTree.FromPolygons(cloud[i].tolist(), armfaces)
        data[i] = outward(
            data[i].reshape(-1, 3),
            directions[i],
            surf,
            gap=0.008,
            reach=0.115,
            faces=f,
            passes=1,
        ).reshape(data[i].shape)
    sleeve = garment("Sleeve" + str(j), data, False)
    sleeve.data.materials[0] = silk
for ob in (body, ground, skirt):
    for m in list(ob.modifiers):
        if m.type == "COLLISION":
            ob.modifiers.remove(m)
sub.show_viewport = True
s.render.engine = "CYCLES"
s.cycles.use_denoising = True
prefs = b.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "OPTIX"
if any(dev.use for dev in prefs.devices):
    s.cycles.device = "GPU"
s.render.resolution_percentage = 100
s.render.resolution_x = 1120
s.render.resolution_y = 1260
s.cycles.samples = 12
s.frame_set(42)
s.render.filepath = str(out / "reach.png")
b.ops.wm.save_as_mainfile(filepath=str(out / "Tide.blend"), compress=True)
b.ops.render.render(write_still=True)
s.frame_set(61)
s.render.filepath = str(out / "counter.png")
b.ops.render.render(write_still=True)
s.render.resolution_x = 736
s.render.resolution_y = 828
s.cycles.samples = 5
s.render.use_persistent_data = True
s.render.filepath = str(out / "frames" / "f")
b.ops.render.render(animation=True)
