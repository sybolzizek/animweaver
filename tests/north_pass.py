import bpy as b, numpy as np, sys, random, math
from pathlib import Path
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.local_delta import local_difference
from operators.finish import finish

s = b.context.scene
s.frame_set(90)
out = Path("../../experiments/ink-face").resolve()
o = s.objects["Body"]
head = s.objects["Head"]
h = np.array(s.objects["Skeleton"].data.bones["head"].head_local)
p = np.array([v.co for v in o.data.vertices])
x, y, z = ((p - h) * 1000).T
a = abs(x)


def target(file):
    t = np.loadtxt(file)
    r = np.zeros((20000, 3))
    r[t[:, 0].astype(int)] = t[:, 1:]
    return r[: len(p), [0, 2, 1]] * [100, -100, 100]


def g(u, v, w, l):
    return np.exp(-(((a - u) / w) ** 2) - ((z - v) / l) ** 2)


def clamp(t):
    return np.clip(t, 0, 1)


front = clamp((-y - 27) / 24)
eye = g(32, 44, 21, 12)
delta, shift = local_difference(
    target(out.parent / "kinetic-assets/asian-male-young.target"),
    target(out / "old.target"),
    (z > 35) & (z < 54) & (y < -65),
    0.46 * front * clamp((z + 59) / 26) * clamp((95 - z) / 35) * (1 - eye) ** 2,
)
delta[:, 0] += (
    np.sign(x)
    * (4.8 * g(54, -15, 19, 25) + 2 * g(48, 25, 18, 13) + 1.4 * g(14, -20, 9, 9))
    * clamp((-y + 15) / 32)
)
delta[:, 1] += front * (
    -3.4 * g(23, 56 + 0.13 * a, 23, 8)
    - 2 * g(48, 22, 15, 11)
    + 2.8 * g(40, -3, 11, 16)
    - 3.1 * g(7, -38, 19, 11)
    - 1.8 * g(5, 25, 7, 15)
    + 1.25 * g(32, 32, 14, 4)
    + 1.3 * g(18 - 0.35 * z, -6, 2.7, 13)
    - 1.2 * g(13, -8, 6, 12)
)
delta[:, 2] += front * (
    -1.55 * g(13, 53, 12, 6) - 1.6 * g(21, -22, 6, 6) - 1.4 * g(10, -39, 21, 14)
)
key = o.shape_key_add(name="North pass | structure", from_mix=False)
key.data.foreach_set("co", (p + delta * 0.001).astype("f").ravel())
key.value = 1
o.modifiers["Smooth"].render_levels = 3
o.modifiers["Smooth"].levels = 2
for name in ("Travel hat", "Brows"):
    s.objects[name].hide_render = True
for ob in s.objects:
    if ob.parent == head and ob.name.startswith("Trim"):
        ob.hide_render = True
b.context.view_layer.update()
H = head.matrix_world.copy()
ev = o.evaluated_get(b.context.evaluated_depsgraph_get())
T = H.inverted() @ ev.matrix_world
tree = BVHTree.FromPolygons(
    [T @ v.co for v in ev.data.vertices],
    [tuple(poly.vertices) for poly in ev.data.polygons],
)
random.seed(29)
R = random.random
hair = finish(
    "Charcoal",
    [(0.25, (0.004, 0.002, 0.001)), (0.7, (0.032, 0.015, 0.008))],
    (0.38, 0.6),
    120,
    400,
    0.00002,
)
silver = finish(
    "Pewter",
    [(0.25, (0.06, 0.048, 0.043)), (0.7, (0.23, 0.2, 0.16))],
    (0.45, 0.7),
    90,
    300,
    0.00001,
)
verts = []
faces = []
ids = []


def strand(u, v, dx, dz, lift, r, grey):
    root, normal, _, _ = tree.ray_cast(
        Vector((u * 0.001, -0.21, v * 0.001)), Vector((0, 1, 0)), 0.158
    )
    if root is None or normal.y > -0.21:
        return
    d = Vector((dx, 0, dz))
    d.y = -(normal.x * dx + normal.z * dz) / normal.y
    w = d.cross(normal).normalized()
    start = len(verts)
    for i in range(4):
        t = i / 3
        center = root + 0.001 * (
            d * t
            + normal * (0.02 + lift * t * (1.6 - 0.6 * t))
            + w * (0.09 * math.sin(t * 3))
        )
        for j in range(3):
            ang = 2 * math.pi * j / 3
            verts.append(
                center
                + 0.001
                * r
                * (1 - 0.96 * t**2)
                * (w * math.cos(ang) + normal * math.sin(ang))
            )
            if i:
                k = start + i * 3
                l = (j + 1) % 3
                faces.append((k + j - 3, k + l - 3, k + l, k + j))
                ids.append(grey)


for sign in [-1, 1]:
    for i in range(1600):
        t = R()
        u = 11 + 39 * t
        v = 52 + 8 * math.sin(t * 2.35) + random.gauss(0, 1.45) * (1.3 - 0.7 * t)
        strand(
            sign * u,
            v,
            sign * (2 + 3 * t + R()),
            3.9 - 5.6 * t + R(),
            0.38 + R() * 0.55,
            0.035 + R() * 0.045,
            int(R() < 0.035),
        )
    for i in range(23000):
        u = R() * 62
        v = R() * 74 - 53
        if (
            v < -32 + min(18, u * 0.29)
            and v < -31 + u * 0.16
            or (v < -19 and u > 24)
            or (u > 44 and v < (u - 44) * 2 - 12)
        ):
            length = 0.42 + R() ** 2 * (1.3 + 3 * math.exp(-((u / 24) ** 2)))
        elif 1 < u < 25 and -15 - 0.27 * u < v < -9 - 0.28 * u and R() > 0.22:
            length = 1.7 + R() * 3
        elif u < 8 and -32 < v < -27 and R() > 0.58:
            length = 1 + R()
        else:
            continue
        strand(
            sign * u,
            v,
            sign * length * (R() * 0.55 + (0.45 if v > -21 else -0.33)),
            -length,
            0.28 + R() * 0.36,
            0.026 + R() * 0.034,
            int(R() < 0.09),
        )
me = b.data.meshes.new("Short groom")
me.from_pydata(verts, [], faces)
me.update()
me.materials.append(hair)
me.materials.append(silver)
me.polygons.foreach_set("material_index", np.array(ids, "i"))
me.polygons.foreach_set("use_smooth", np.ones(len(ids), bool))
ob = b.data.objects.new("Brows and salt stubble", me)
s.collection.objects.link(ob)
ob.parent = head
mat = b.data.materials["Skin"]
nt = mat.node_tree
bs = nt.nodes.get("Principled BSDF")
mix = next(n for n in nt.nodes if n.type == "MIX_RGB")
mix.inputs[2].default_value = (0.64, 0.475, 0.39, 1)
bs.inputs["Subsurface Weight"].default_value = 0.085
L = nt.links.new
N = lambda k: nt.nodes.new("ShaderNode" + k)
coord = N("TexCoord")
prev = next(n for n in nt.nodes if n.type == "BUMP")
for scale, depth in [(102, 0.000105), (1070, 0.000073)]:
    noise = N("TexNoise")
    L(coord.outputs["Object"], noise.inputs[0])
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 3
    bump = N("Bump")
    bump.inputs["Distance"].default_value = depth
    bump.inputs["Strength"].default_value = 0.56
    L(noise.outputs[0], bump.inputs["Height"])
    L(prev.outputs[0], bump.inputs["Normal"])
    prev = bump
    if scale == 102:
        ramp = N("ValToRGB")
        ramp.color_ramp.elements[0].position = 0.22
        ramp.color_ramp.elements[0].color = (0.44, 0.27, 0.21, 1)
        ramp.color_ramp.elements[1].position = 0.67
        L(noise.outputs[0], ramp.inputs[0])
        m = N("MixRGB")
        m.blend_type = "MULTIPLY"
        m.inputs[0].default_value = 0.52
        L(mix.outputs[0], m.inputs[1])
        L(ramp.outputs[0], m.inputs[2])
        L(m.outputs[0], bs.inputs["Base Color"])
L(prev.outputs[0], bs.inputs["Normal"])
L(noise.outputs[0], bs.inputs["Roughness"])
for obj in s.objects:
    if obj.type == "LIGHT":
        obj.location = H @ Vector(
            (obj.location.x, obj.location.y, obj.location.z - 1.41)
        )
        obj.rotation_euler = (
            (H @ Vector((0, -0.07, 0.04)) - obj.location)
            .to_track_quat("-Z", "Y")
            .to_euler()
        )
s.objects["Area"].data.size = 0.43
s.objects["Area"].data.energy = 25
s.objects["Area.001"].data.energy = 2.7
s.world.color = (0.035, 0.045, 0.058)
cam = b.data.objects.new("Portrait", b.data.cameras.new("85mm"))
s.collection.objects.link(cam)
s.camera = cam
cam.data.lens = 85
s.render.resolution_x = 1080
s.render.resolution_y = 1260
s.cycles.samples = 40

s.render.use_persistent_data = True
prefs = b.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "OPTIX"
s.cycles.device = "GPU"
for angle in [36, 0, 88]:
    target = H @ Vector((0, -0.038, 0.048))
    cam.location = target + H.to_3x3() @ Matrix.Rotation(
        math.radians(angle), 3, "Z"
    ) @ Vector((0, -0.779, 0.009))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    s.render.filepath = str(out / f"view{angle}.png")
    if angle == 36:
        b.ops.wm.save_as_mainfile(filepath=str(out / "NorthPass.blend"), compress=True)
    b.ops.render.render(write_still=True)
