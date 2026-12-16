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


from operators.tailoring import Pattern
import json

pat = Pattern()
pins = {}
materials = []


def pin(ids, w=1):
    for i in np.ravel(ids):
        pins[int(i)] = w


def collider(ob):
    ob.modifiers.new("Collision", "COLLISION")
    ob.collision.thickness_outer = 0.006
    ob.collision.cloth_friction = 7
    return ob


group("Dress form")
collider(
    body(
        [
            [-0.7, 0.446, 0.288, 0],
            [0, 0.479, 0.308, 0],
            [0.7, 0.549, 0.308, 0],
            [1.26, 0.659, 0.317, 0],
            [1.469, 0.638, 0.256, 0],
            [1.595, 0.363, 0.213, 0],
            [1.712, 0.218, 0.185, 0],
            [2, 0.184, 0.164, 0],
        ],
        stand,
        "Torso",
    )
)
body([[1.992, 0.185, 0.167, 0], [2.005, 0.185, 0.167, 0]], thread, "Cap")
# A folded ivory undershirt stays inside the outer closure.
body(
    [
        [0.65, 0.552, 0.321, 0],
        [1.26, 0.667, 0.331, 0],
        [1.477, 0.646, 0.267, 0],
        [1.61, 0.363, 0.228, 0],
        [1.727, 0.22, 0.192, 0],
        [1.805, 0.209, 0.19, 0],
    ],
    linen,
    "Underlayer",
)
for side in [-1, 1]:
    collider(
        cord(
            [
                (side * 0.582, 0, 1.31),
                (side * 0.89, 0, 1.312),
                (side * 1.34, -0.065, 1.055),
                (side * 1.816, -0.183, 0.718),
            ],
            [0.177, 0.192, 0.15, 0.112],
            stand,
            "Arm",
        )
    )
N = 26
M = 46
K = 30
L = 26


def arc(grid, axis):
    q = np.linalg.norm(np.diff(grid, axis=axis), axis=2)
    return np.cumsum(
        np.pad(q, ((1, 0), (0, 0)) if axis == 0 else ((0, 0), (1, 0))), axis=axis
    )


for side in [-1, 1]:
    fronts = []
    arms = []
    for face in [-1, 1]:
        u, v = np.mgrid[0 : N + 1, 0 : M + 1].astype(float)
        u /= N
        z = -0.54 + v * 0.05
        r = np.clip((v - K) / (M - K), 0, 1)
        z = np.where(v > K, 0.96 + 0.68 * r, z)
        # Measured half widths. Open armhole boundaries mate to sleeve cap.
        w, h, edge = np.moveaxis(
            profile(
                [
                    [-0.54, 0.703, 0.435, -0.77],
                    [0, 0.56, 0.382, -0.63],
                    [0.61, 0.684, 0.417, -0.264],
                    [0.96, 0.794, 0.419, 0.00],
                    [1.37, 0.801, 0.4, 0.22],
                    [1.64, 0.794, 0.34, 0.349],
                ],
                z,
            ),
            -1,
            0,
        )
        start = edge if face < 0 else 0 * z
        angle = start + (pi / 2 - start) * u
        x = w * sin(angle)
        depth = h * cos(angle) + 0.012
        shoulder = np.clip((r - 0.52) / 0.48, 0, 1) ** 2
        # back neck opening
        x = x * (1 - shoulder) + shoulder * (0.264 + 0.53 * u)
        depth = depth * (1 - shoulder) + shoulder * 0.012
        depth += 0.274 * np.sqrt(np.clip(4 * r * (1 - r), 0, 1)) * u**3
        if face < 0 and side == 1:
            depth += 0.051 * (1 - u) ** 2 * (1 - shoulder)
        z += r**3 * 0.174 * (1 - u) ** 2
        g = np.stack([side * (x + (0.006 if face > 0 else 0)), face * depth, z], 2)
        dist = arc(g, 0)
        flat = np.stack([(dist - dist[-1]) * 1.025 + 4 * len(pat.parts), z * 1.035], 2)
        a = pat.panel(f"Body {side} {face}", flat, g, flip=side * face > 0)
        fronts.append(a)
        pin(a[:, 0])
        pin(a[:, 11])
        pin(a[:, -1])
        pin(a[0, K:])
        if face < 0:
            pin(a[:2, :])
            pin(a[2:5, :], 0.72)
        mats = np.zeros((N, M), int)
        if face < 0:
            mats[:4] = 1
            mats[0] = 2
        mats[:, :2] = 1
        materials.extend(mats.ravel())
        if face == 1:
            if side < 0:
                back = a[0, : K + 6]
            else:
                pat.sew(back, a[0, : K + 6])
        t, j = np.mgrid[0 : L + 1, 0 : M - K + 1].astype(float)
        t /= L
        j /= M - K
        y = 0.012 + (0.274 + 0.135 * t) * np.sqrt(4 * j * (1 - j))
        x = 0.818 + 1.157 * t + 0.19 * t * (j - 0.5)
        z = 0.96 + 0.68 * j - 0.61 * t - 0.95 * t * (1 - j)
        g = np.stack([side * x, face * y - 0.189 * t, z], 2)
        ar = arc(g, 1)
        flat = np.stack([1.36 * t + len(pat.parts) * 4, ar - ar[:, -1:] + 0.02 * t], 2)
        sleeve = pat.panel(f"Sleeve {side} {face}", flat, g, flip=side * face > 0)
        arms.append(sleeve)
        pat.sew(a[-1, K:], sleeve[0])
        mats = np.zeros((L, M - K), int)
        mats[-5:] = 1
        mats[-1] = 2
        materials.extend(mats.ravel())
    pat.sew(fronts[0][-1, : K + 1], fronts[1][-1, : K + 1])
    pat.sew(fronts[0][:, -1], fronts[1][:, -1])
    for j in [0, -1]:
        pat.sew(arms[0][:, j], arms[1][:, j])
ob, mod = pat.cloth("Eight panels", pins, quality=9, clearance=0.005, force=8.0)
cfg = mod.settings
cfg.bending_stiffness = 0.21
cfg.tension_stiffness = 34
cfg.compression_stiffness = 28
cfg.shear_stiffness = 16
cfg.mass = 0.24
cfg.air_damping = 4
mod.collision_settings.collision_quality = 3
s.frame_end = 50
mod.point_cache.frame_end = 50
rest, start, faces, e, uv = pat.arrays()


def dye(o):
    for m in [wool, border, linen]:
        o.data.materials.append(m)
    o.data.polygons.foreach_set("material_index", np.array(materials, dtype="i"))


dye(ob)
s.frame_set(1)
b.ops.wm.save_as_mainfile(filepath=str(out / "Sew.blend"), compress=True)
report = []
for f in range(1, 51):
    s.frame_set(f)
    q = ob.evaluated_get(b.context.evaluated_depsgraph_get())
    p = np.array([v.co[:] for v in q.data.vertices])
    gaps = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)
    report.append([f, float(gaps.mean()), float(gaps.max()), float(np.max(abs(p)))])
    if f % 10 == 0:
        print(report[-1], flush=True)
(out / "simulation.json").write_text(json.dumps(report))
ob.hide_render = True
ob.hide_set(True)
mod.show_viewport = False
group("Settled")
verts, polys, mapping = pat.join(p)
robe = mesh("Sewn robe", (verts, polys), wool)
robe.data.materials.clear()
dye(robe)
robe.data.uv_layers.new().data.foreach_set("uv", uv[faces].astype("f").ravel())
sm = robe.modifiers.new("Finish", "SUBSURF")
sm.levels = 2
sm.render_levels = 2
th = robe.modifiers.new("Lining", "SOLIDIFY")
th.thickness = 0.009
# derive trim from the same subdivision surface
b.context.view_layer.update()
for name, (ids, *_) in pat.parts.items():
    if name.startswith("Body") and name.endswith(" 1"):
        continue
    grid = verts[mapping[ids]]
    if "Body" in name:
        grid = grid[:5]
    else:
        grid = grid[-6:]
    for i in [0, 1, -1]:
        curve = grid[i]
        geom = mesh("Braid", sweep(path(curve, 90), 0.0045, 0.0045), thread)
        shrink = geom.modifiers.new("Follow textile", "SHRINKWRAP")
        shrink.target = robe
        shrink.wrap_method = "NEAREST_SURFACEPOINT"
        shrink.offset = 0.004
body([[-0.11, 0.589, 0.451, 0], [0.14, 0.589, 0.451, 0]], black, "Sash")
for z in [-0.101, -0.076, 0.102, 0.127]:
    body([[z, 0.593, 0.454, 0], [z + 0.008, 0.593, 0.454, 0]], thread, "Binding")
for i in range(18):
    a = 2 * pi * i / 18
    ell([0.59 * sin(a), -0.454 * cos(a), 0.012], [0.023] * 3, thread)
for r, m, y in [
    (0.13, thread, -0.46),
    (0.107, border, -0.488),
    (0.082, thread, -0.501),
    (0.071, jade, -0.518),
]:
    ell([0, y, 0.012], [r, 0.031, r], m)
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
    ("Robe", -19, 4.99, 0.695),
    ("Front", 0, 4.99, 0.695),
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
    if name == "Robe":
        b.ops.wm.save_as_mainfile(filepath=str(out / "Robe.blend"), compress=True)
    b.ops.render.render(write_still=True)
