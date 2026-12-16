"""Run on the independently settled inner garment, after cloud_maps.mjs."""

from pathlib import Path
import sys
import bpy as b
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.tailoring import Pattern, static_layer, settle
from operators.textile import vector_textile
from operators.freeform import path

s = b.context.scene
out = Path(sys.argv[-1]).resolve()
if (out / "Cloud.blend").exists():
    raise FileExistsError(out)
s.frame_set(1)
for o in s.objects:
    if o.name.startswith("Braid"):
        o.hide_render = True
        o.hide_set(True)
robe = b.data.objects["Sewn robe"]
robe.data.materials.clear()


def cloth(name, w, h, c, p):
    return vector_textile(
        name,
        out / (name + ".rgb"),
        w,
        h,
        c,
        p,
        (0.81, 0.473, 0.146),
        0.61,
        0.16,
        0.00125,
    )


for m in [
    cloth("Ground", 1024, 1536, (0.009, 0.022, 0.047), (0.032, 0.11, 0.162)),
    cloth("Lapel", 256, 2048, (0.007, 0.015, 0.028), (0.031, 0.054, 0.067)),
    cloth("Cuff", 384, 1536, (0.009, 0.021, 0.044), (0.043, 0.082, 0.114)),
]:
    robe.data.materials.append(m)
uv = robe.data.uv_layers.active.data
for f in robe.data.polygons:
    idx = f.index % (26 * 62)
    if idx < 26 * 46:
        f.material_index = int(idx // 46 < 4 and (f.index // (26 * 62)) % 2 == 0)
    else:
        f.material_index = 2 if (idx - 26 * 46) // 16 >= 21 else 0
    for j in f.loop_indices:
        u, v = uv[j].uv
        if f.material_index == 1:
            uv[j].uv = (u * 6.5, v)
        if f.material_index == 2:
            uv[j].uv = ((1 - u) * 5.2, v)
under = b.data.objects["Underlayer"]
under.data.materials[0].node_tree.nodes.get("Principled BSDF").inputs[
    0
].default_value = (0.28, 0.38, 0.41, 1)
# Freeze the inner solve and the sash as a one-way contact surface.
coll = static_layer([robe, b.data.objects["Sash"]], clearance=0.004)
tree = BVHTree.FromObject(robe, b.context.evaluated_depsgraph_get())
pat = Pattern()
pins = {}
for sign in [-1, 1]:
    n = 145
    spine = path(
        [
            [0.51, -0.61, -0.75],
            [0.485, -0.55, 0.25],
            [0.485, -0.49, 1.25],
            [0.485, -0.362, 1.586],
            [0.485, -0.19, 1.749],
            [0.485, 0, 1.807],
            [0.485, 0.19, 1.749],
            [0.485, 0.362, 1.586],
            [0.485, 0.49, 1.25],
            [0.485, 0.55, 0.25],
            [0.51, 0.61, -0.75],
        ],
        n,
    )
    g = np.broadcast_to(spine, (11, n, 3)).copy()
    u, t = np.mgrid[-1:1:11j, 0:1:145j]
    g[:, :, 0] = sign * (g[:, :, 0] + u * (0.119 + 0.039 * (2 * t - 1) ** 2))
    g[:, :, 1] += 0.014 * np.sin(4 * u + 0.5 * np.cos(17 * t)) * (2 * t - 1) ** 2
    mid = n // 2
    for row in g:
        hit = tree.ray_cast((row[mid, 0], 0, 3), (0, 0, -1))[0]
        if hit is None:
            raise ValueError("missing shoulder")
        row[:, 2] += (hit.z + 0.013 - row[mid, 2]) * np.exp(
            -(((t[0] - 0.5) / 0.034) ** 2)
        )
    flat = np.stack(
        [
            u * (0.119 + 0.039 * (2 * t - 1) ** 2) + sign,
            t * np.linalg.norm(np.diff(spine, axis=0), axis=1).sum(),
        ],
        2,
    )
    a = pat.panel("Stole" + str(sign), flat, g, flip=sign < 0)
    for i in a[:, mid]:
        pins[i] = 1.0
ob, mod = pat.cloth(
    "Shoulder drape", pins, quality=8, clearance=0.005, self_collision=True
)
mod.settings.bending_stiffness = 0.12
mod.settings.air_damping = 5
mod.settings.mass = 0.23
mod.settings.use_sewing_springs = False
ob.data.materials.append(
    cloth("Mantle", 256, 3072, (0.021, 0.077, 0.145), (0.082, 0.225, 0.301))
)
s.frame_end = 42
b.ops.wm.save_as_mainfile(filepath=str(out / "Layers.blend"), compress=True)
result = settle(ob, mod, coll, 42, name="Silk mantle")
ob.hide_set(True)
ob.hide_render = True
mod.show_viewport = False
for o in coll.objects:
    o.hide_set(True)
q = np.array([v.co[:] for v in result.data.vertices])
if np.abs(q).max() > 4:
    raise ValueError("unstable solve")
result.data.polygons.foreach_set("use_smooth", np.ones(len(result.data.polygons), bool))
sub = result.modifiers.new("Smooth", "SUBSURF")
sub.levels = 2
sub.render_levels = 2
th = result.modifiers.new("Lining", "SOLIDIFY")
th.thickness = 0.008
th.offset = 0
for ids, *_ in pat.parts.values():
    gaps = [tree.find_nearest(Vector(p))[3] for p in q[ids[:, 68:77]].reshape(-1, 3)]
    print("Shoulder distances", np.percentile(gaps, [0, 50, 95, 100]), flush=True)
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
        14 * np.sin(ang),
        -14 * np.cos(ang),
        z + (0.84 if name != "Storm" else -1.5),
    )
    cam.rotation_euler = (
        (Vector((0, 0, z)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    )
    cam.data.ortho_scale = width
    s.render.filepath = "//" + name + ".png"
    if name == "Studio":
        b.ops.wm.save_as_mainfile(filepath=str(out / "Cloud.blend"), compress=True)
    b.ops.render.render(write_still=True)
