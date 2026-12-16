from pathlib import Path
import sys, math
import bpy as b
import numpy as np
from mathutils import Matrix, Vector, Euler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.costume_bind import attach, bind
from operators.freeform import loft, sweep, path, sheet
from operators.finish import finish
from operators.blender_motion import bake_deformation_motion
from operators.surface_fields import field_range as ramp

out = Path(sys.argv[-1]).resolve()
out.mkdir(exist_ok=True)
s = b.context.scene
s.frame_start = 1
s.frame_end = 72
s.render.fps = 24
s.frame_set(1)
for o in list(s.objects):
    if o.type != "MESH" or o.hide_render or o.name == "Cap":
        b.data.objects.remove(o, do_unlink=True)
old = list(s.objects)
for o in old:
    for mod in list(o.modifiers):
        if mod.type == "COLLISION":
            o.modifiers.remove(mod)


def mat(name, a, c, rough=0.36, metal=0):
    return finish(
        name, [(0.22, a), (0.77, c)], (rough - 0.08, rough + 0.1), 9, 146, 0.0008, metal
    )


ink = mat("Obsidian", (0.004, 0.007, 0.013), (0.019, 0.037, 0.058), 0.38, 0.38)
cloth = mat("Woven indigo", (0.004, 0.011, 0.025), (0.022, 0.062, 0.095), 0.58)
red = mat("Cinnabar", (0.077, 0.003, 0.003), (0.43, 0.019, 0.007), 0.44)
gold = mat("Gilt", (0.21, 0.079, 0.014), (0.87, 0.529, 0.171), 0.28, 0.86)
ivory = mat("Ivory", (0.51, 0.376, 0.218), (0.94, 0.87, 0.716), 0.32)
dark = mat("Hide", (0.008, 0.005, 0.004), (0.043, 0.022, 0.014), 0.56)
ad = b.data.armatures.new("Wayfarer")
rig = b.data.objects.new("Wayfarer", ad)
s.collection.objects.link(rig)
b.context.view_layer.objects.active = rig
rig.select_set(True)
b.ops.object.mode_set(mode="EDIT")


def bone(name, pt, parent=None):
    e = ad.edit_bones.new(name)
    e.head = pt
    e.tail = Vector(pt) + Vector((0, 0, 0.35))
    if parent:
        e.parent = ad.edit_bones[parent]


bone("Belt", (0, 0, 0))
bone("Chest", (0, 0, 0.16), "Belt")
bone("Mask", (0, 0, 1.76), "Chest")
for j in (-1, 1):
    bone("Raise" + str(j), (0.64 * j, 0, 1.37), "Chest")
    bone("Reach" + str(j), (1.28 * j, -0.06, 1.06), "Raise" + str(j))
b.ops.object.mode_set(mode="OBJECT")
b.context.view_layer.update()
for o in old:
    if o.name in [
        "Sewn robe",
        "Contact fitted mantle",
        "Arm",
        "Arm.001",
        "Torso",
        "Underlayer",
    ]:
        x, y, z = np.array([o.matrix_world @ v.co for v in o.data.vertices]).T
        w = ramp(z, 0.12, 0.91)
        arm = ramp(abs(x), 0.57, 1.045) if o.name.startswith(("Arm", "Sewn")) else 0 * x
        lower = ramp(abs(x), 1.12, 1.64)
        weights = {"Belt": (1 - w) * (1 - arm), "Chest": w * (1 - arm)}
        for j in [-1, 1]:
            weights["Raise" + str(j)] = arm * (j * x > 0) * (1 - lower)
            weights["Reach" + str(j)] = arm * (j * x > 0) * lower
        bind(o, rig, weights)
        if o.name in ["Underlayer", "Torso", "Arm", "Arm.001"]:
            o.data.materials.clear()
            o.data.materials.append(ink)
    else:
        attach(o, rig, "Belt")


def mesh(name, p, f, m, bone=None):
    me = b.data.meshes.new(name)
    me.from_pydata(p.tolist(), [], list(map(tuple, f)))
    me.update()
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    ob = b.data.objects.new(name, me)
    s.collection.objects.link(ob)
    me.materials.append(m)
    if bone:
        attach(ob, rig, bone)
    return ob


L, pi, cos, sin = np.linspace, np.pi, np.cos, np.sin
a = L(0, 2 * pi, 160, endpoint=False)


def turn(name, profile, m, bone, center=(0, 0, 0)):
    rings = [
        np.c_[rx * sin(a), -ry * cos(a), np.full(len(a), z)] + center
        for z, rx, ry in profile
    ]
    return mesh(name, *loft(rings, True), m, bone)


def tube(p, w, m, bone):
    return mesh("Cord", *sweep(p, w, w), m, bone)


def oval(pt, r, m, bone):
    return turn(
        "Cabochon",
        [(r[2] * sin(t), r[0] * cos(t), r[1] * cos(t)) for t in L(-1.53, 1.53, 19)],
        m,
        bone,
        pt,
    )


# Long pleated skirt
def skirt(t, a):
    r = (
        0.504
        + 0.343 * t
        + 0.053 * t * cos(19 * a + 0.8 * t)
        + 0.029 * t * sin(31 * a - 1.2 * t)
    )
    return np.stack(
        [r * sin(a), -0.819 * r * cos(a), 0.038 - 2.48 * t + 0.072 * t * cos(5 * a)],
        axis=-1,
    )


rings = np.array([skirt(t, a) for t in L(1, 0, 65)])
mesh("Pleated skirt", *loft(rings, True), cloth, "Belt")
for t, w, m in [(1, 0.017, gold), (0.967, 0.012, gold), (0.94, 0.007, red)]:
    tube(skirt(t, L(0, 2 * pi, 284)), w, m, "Belt")
for j in [-1, 1]:
    for angle in [0.29, 0.34, 1.17]:
        t = L(0.03, 1, 84)
        tube(skirt(t, j * (angle + 0.075 * t)), 0.009, gold, "Belt")
    oval((j * 0.38, -0.10, -2.46), (0.197, 0.215, 0.42), ink, "Belt")
    oval((j * 0.38, -0.269, -2.69), (0.211, 0.398, 0.156), dark, "Belt")
    oval((j * 0.38, -0.269, -2.796), (0.216, 0.401, 0.064), ink, "Belt")
    oval((j * 0.38, -0.269, -2.764), (0.212, 0.396, 0.031), gold, "Belt")
# Hood, lacquer mask, brows
turn(
    "Cowl",
    [
        (1.68, 0.216, 0.21),
        (1.92, 0.29, 0.28),
        (2.17, 0.345, 0.334),
        (2.42, 0.30, 0.30),
        (2.57, 0.19, 0.20),
    ],
    ink,
    "Mask",
)
for z in [1.76, 1.805, 1.85]:
    tube(
        np.c_[0.301 * sin(a), -0.302 * cos(a), z + 0.042 * sin(2 * a)],
        0.046,
        red,
        "Mask",
    )


def face(u, v):
    width = 0.298 * (0.49 + 0.51 * sin(pi * (0.10 + 0.75 * v)))
    x = u * width
    z = 1.876 + 0.608 * v + 0.084 * u * u * (1 - v)
    y = (
        -0.36
        + 0.192 * u**2
        - 0.068 * np.exp(-u * u * 42 - ((v - 0.39) / 0.225) ** 2)
        + 0.013 * cos(v * 10)
    )
    return np.stack([x, y, z], axis=-1)


u, v = np.mgrid[-1:1:85j, 0:1:73j]
p, f, _ = sheet(face(u, v))
mask = mesh("Porcelain mask", p, f, ivory, "Mask")
mask.modifiers.new("Rim", "SOLIDIFY").thickness = 0.012
for j in [-1, 1]:
    t = L(0, 1, 38)
    for h, w, m in [(0, 0.029, ink), (0.066, 0.009, red), (-0.064, 0.007, gold)]:
        points = face(j * (0.135 + 0.721 * t), 0.512 + 0.137 * t**2 + h)
        points[:, 1] -= 0.008
        tube(points, 0.001 + w * sin(pi * t) ** 0.8, m, "Mask")
    pts = face(j * (0.36 + 0.46 * t), 0.435 - 0.28 * t + 0.265 * t**3)
    pts[:, 1] -= 0.009
    tube(pts, 0.002 + 0.011 * sin(pi * t), red, "Mask")
    oval((j * 0.137, -0.343, 2.212), (0.012, 0.016, 0.018), gold, "Mask")
t = L(-1, 1, 32)
tube(
    face(t * 0.335, 0.212 + 0.027 * t * t) - [0, 0.004, 0],
    0.002 + 0.005 * (1 - t * t),
    ink,
    "Mask",
)
# Broad rain hat and ribbing
turn(
    "Rain hat",
    [
        (2.432, 0.882, 0.882),
        (2.46, 0.89, 0.89),
        (2.508, 0.69, 0.69),
        (2.67, 0.264, 0.264),
        (2.725, 0.145, 0.145),
        (2.736, 0.042, 0.042),
    ],
    ink,
    "Mask",
)
for r, z, w in [
    (0.89, 2.46, 0.014),
    (0.852, 2.472, 0.006),
    (0.27, 2.671, 0.013),
    (0.136, 2.735, 0.021),
]:
    tube(np.c_[r * sin(a), -r * cos(a), a * 0 + z], w, gold, "Mask")
for angle in L(0, 2 * pi, 57)[:-1]:
    r = np.array([0.14, 0.267, 0.69, 0.888])
    tube(
        np.c_[r * sin(angle), -r * cos(angle), [2.729, 2.678, 2.513, 2.462]],
        0.004,
        gold,
        "Mask",
    )
oval((0, 0, 2.78), (0.067, 0.067, 0.094), gold, "Mask")
for j in [-1, 1]:
    for k in range(3):
        t = L(0, 1, 26)
        tube(
            np.c_[
                j * (0.61 + 0.037 * k + 0.013 * sin(t * pi)),
                t * 0.04 - 0.49,
                2.45 - t * (0.41 + 0.08 * k),
            ],
            0.006,
            red,
            "Mask",
        )
        oval(
            (j * (0.61 + 0.037 * k), -0.45, 2.04 - 0.08 * k),
            (0.019, 0.019, 0.033),
            gold,
            "Mask",
        )


def library(folder, file):
    col = b.data.collections.new(file)
    with b.data.libraries.load(str(out.parent / folder / (file + ".blend"))) as (
        source,
        target,
    ):
        target.objects = source.objects
    for o in target.objects:
        if (
            o
            and o.type == "MESH"
            and not o.hide_render
            and not o.name.startswith("Plane")
        ):
            col.objects.link(o)
    return col


mantle = library("azure-mantle-01", "Mantle")
bracer = library("bracer-01", "Bracer")


def instance(col, transform, name):
    ob = b.data.objects.new(col.name, None)
    s.collection.objects.link(ob)
    ob.instance_type = "COLLECTION"
    ob.instance_collection = col
    ob.matrix_world = transform
    b.context.view_layer.update()
    attach(ob, rig, name)


for j in [-1, 1]:
    upper = "Raise" + str(j)
    fore = "Reach" + str(j)
    instance(
        mantle,
        Matrix.Translation((j * 0.933, -0.214, 1.44))
        @ Matrix.Rotation(j * 0.44, 4, "Z")
        @ Matrix.Rotation(j * 0.30, 4, "Y")
        @ Matrix.Scale(0.287, 4)
        @ Matrix.Translation((0, 0, -1.71)),
        upper,
    )
    direction = Vector((j * 0.82, -0.39, -0.5)).normalized()
    pos = Vector((j * 1.85, -0.103, 0.73))
    instance(
        bracer,
        Matrix.Translation(pos)
        @ (-direction).to_track_quat("X", "Z").to_matrix().to_4x4()
        @ Matrix.Scale(0.157, 4),
        fore,
    )
    tube(np.array([pos + direction * t for t in [-0.36, 0.3]]), 0.093, ink, fore)
    hand = pos + direction * 0.327
    oval(hand, (0.134, 0.084, 0.113), dark, fore)
    for k in range(4):
        start = hand + Vector((j * 0.034, -0.023, 0.076 - 0.044 * k))
        end = start + direction * (0.198 - 0.02 * abs(k - 1.4))
        tube(
            path(
                [
                    start,
                    (start + end) * 0.5 + Vector((0, -0.018, 0.007)),
                    end + Vector((0, 0.036, -0.02)),
                ],
                14,
            ),
            L(0.032, 0.018, 14),
            dark,
            fore,
        )
    tube(
        path(
            [
                hand,
                hand + Vector((j * 0.025, -0.097, 0.044)),
                hand + Vector((j * 0.115, -0.118, 0.019)),
            ],
            16,
        ),
        L(0.053, 0.026, 16),
        dark,
        fore,
    )
# Absolute pose keys in rest axes
for frame, yaw, pitch, look, nod, l, r, fw in [
    (1, -0.28, 0.064, -0.17, 0.16, 9, 13, 2),
    (13, -0.22, 0.05, 0.21, -0.04, 10, 11, 5),
    (24, 0.03, 0.02, 0.25, -0.10, 1, -11, 19),
    (36, 0.35, -0.024, 0.12, -0.06, -9, -32, 32),
    (44, 0.38, -0.01, 0.04, 0.04, -7, -29, 34),
    (58, 0.10, 0.089, -0.24, 0.15, 4, 0, 18),
    (72, -0.28, 0.064, -0.17, 0.16, 9, 13, 2),
]:

    def rot(name, x, y, z):
        pb = rig.pose.bones[name]
        q = pb.bone.matrix_local.to_quaternion()
        pb.rotation_quaternion = q.inverted() @ Euler((x, y, z)).to_quaternion() @ q
        pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    rot("Chest", pitch, 0, yaw)
    rot("Mask", nod, 0, look)
    for j, degrees in [(-1, l), (1, r)]:
        rot(
            "Raise" + str(j), 0, j * math.radians(degrees), -j * math.radians(fw * 0.46)
        )
        rot(
            "Reach" + str(j),
            0,
            -j * math.radians(fw * 0.36),
            -j * math.radians(fw * 0.53),
        )
s.frame_set(1)
# Cloth pendants
u, v = np.mgrid[-1:1:9j, 0:1:42j]
p, f, _ = sheet(
    np.stack(
        [
            0.25 + 0.081 * u + 0.41 * v,
            -0.496 - 0.41 * v + 0.018 * cos(4 * u) * v,
            -0.037 - 1.59 * v + 0.052 * u * v,
        ],
        axis=-1,
    )
)
tail = mesh("Sash simulation", p, f, red)
group = tail.vertex_groups.new(name="Anchor")
group.add(list(range(0, len(p), 42)), 1, "REPLACE")
mod = tail.modifiers.new("Silk", "CLOTH")
mod.settings.vertex_group_mass = group.name
mod.settings.quality = 7
mod.settings.mass = 0.16
mod.settings.effector_weights.gravity = 0.54
mod.collision_settings.use_collision = False
mod.point_cache.frame_end = 72
b.ops.object.effector_add(type="WIND", location=(-2, 0.6, -0.6))
wind = b.context.object
wind.rotation_euler = Vector((1, -1, 0.04)).to_track_quat("Z", "Y").to_euler()
for frame, power in [(1, 175), (23, 380), (41, 95), (72, 240)]:
    wind.field.strength = power
    wind.field.keyframe_insert(data_path="strength", frame=frame)
baked = bake_deformation_motion(s, tail, range(1, 73), s.collection)
tail.hide_render = True
tail.hide_set(True)
mod.show_viewport = False
baked.modifiers.new("Edge", "SOLIDIFY").thickness = 0.007
baked.modifiers.new("Smooth", "SUBSURF").render_levels = 1
b.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -2.86))
b.context.object.data.materials.append(
    mat("Slate", (0.007, 0.015, 0.024), (0.033, 0.054, 0.076), 0.55)
)
s.world = b.data.worlds.new("Twilight")
s.world.color = (0.084, 0.114, 0.161)


def aim(o, pt):
    o.rotation_euler = (Vector(pt) - o.location).to_track_quat("-Z", "Y").to_euler()


for loc, power, size, col in [
    ((-4, -4, 6), 820, 3.3, (1, 0.79, 0.59)),
    ((2, 2, 4.5), 1080, 2.6, (0.37, 0.72, 1)),
    ((3, -4, 2), 370, 3, (0.55, 0.74, 1)),
    ((-3, 2, 1), 580, 2, (1, 0.41, 0.16)),
    ((0, -3, 1.9), 74, 2, (1, 0.87, 0.67)),
]:
    b.ops.object.light_add(type="AREA", location=loc)
    lamp = b.context.object
    aim(lamp, (0, 0, 0.5))
    lamp.data.energy = power
    lamp.data.size = size
    lamp.data.color = col
b.ops.object.camera_add(location=(1, -12, 2.95))
cam = s.camera = b.context.object
cam.data.type = "ORTHO"
cam.data.ortho_scale = 6.68
aim(cam, (0, 0, 0.015))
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
s.render.use_border = False
s.render.use_compositing = False
s.render.image_settings.file_format = "PNG"
s.cycles.samples = 18
s.render.resolution_x = 1260
s.render.resolution_y = 1440
s.frame_set(32)
s.render.filepath = str(out / "full.png")
b.ops.file.pack_all()
b.ops.wm.save_as_mainfile(filepath=str(out / "Wayfarer.blend"), compress=True)
b.ops.render.render(write_still=True)
s.frame_set(18)
cam.data.ortho_scale = 3.62
aim(cam, (0, 0, 1.33))
s.render.resolution_x = 1440
s.render.resolution_y = 1120
s.render.filepath = str(out / "detail.png")
b.ops.render.render(write_still=True)
cam.data.ortho_scale = 6.68
aim(cam, (0, 0, 0.015))
s.render.resolution_x = 672
s.render.resolution_y = 768
s.cycles.samples = 5
s.render.use_persistent_data = True
s.render.filepath = str(out / "frames" / "")
(out / "frames").mkdir(exist_ok=True)
s.render.filepath = str(out / "frames" / "f")
b.ops.render.render(animation=True)
