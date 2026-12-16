import sys
from pathlib import Path
import bpy as b
import numpy as np
from mathutils import Vector, Matrix, Quaternion

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.mh_surface import core_points, uvdata, transfer, fit_proxy
from operators.grip_ik import basis, reach
from operators.pose_fit import pose_delta
from operators.surface_fields import field_range as R
from operators.guided_cloth import capture
from operators.freeform import sheet, sweep
from operators.finish import finish

b.ops.wm.read_factory_settings(use_empty=True)
out = Path(sys.argv[-1]).resolve()
out.mkdir(exist_ok=True)
s = b.context.scene
sin, cos, pi = np.sin, np.cos, np.pi
N = 96
s.frame_start = 1
s.frame_end = N
s.render.fps = 24
with b.data.libraries.load(str(out.parent / "tide-01/Tide.blend")) as (src, dst):
    dst.scenes = src.scenes[:1]
old = dst.scenes[0]
for o in list(old.objects):
    if o.type not in ("LIGHT", "CAMERA") and not o.name.startswith("Sleeve1."):
        s.collection.objects.link(o)
b.data.scenes.remove(old)
s.frame_set(1)
rig = s.objects["Skeleton"]
body = s.objects["Body"]
head = s.objects["Head"]
B = rig.data.bones
P = np.array([v.co for v in body.data.vertices])
for o in s.objects:
    if o.animation_data:
        o.animation_data_clear()
    if o.type == "MESH" and o.data.shape_keys and o.data.shape_keys.animation_data:
        o.data.shape_keys.animation_data_clear()
b.context.view_layer.update()


def empty(name):
    o = b.data.objects.new(name, None)
    s.collection.objects.link(o)
    o.rotation_mode = "QUATERNION"
    return o


def mesh(name, p, f, mat):
    me = b.data.meshes.new(name)
    me.from_pydata(np.asarray(p).tolist(), [], list(map(tuple, f)))
    me.update()
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    ob = b.data.objects.new(name, me)
    s.collection.objects.link(ob)
    me.materials.append(mat)
    return ob


def image_mat(name, file, mul, rough, alpha=False):
    m = b.data.materials.new(name)
    m.use_nodes = True
    tree = m.node_tree
    n = tree.nodes
    bs = n.get("Principled BSDF")
    tex = n.new("ShaderNodeTexImage")
    tex.image = b.data.images.load(str(file), check_existing=True)
    tex.location = (-730, 220)
    mix = n.new("ShaderNodeMixRGB")
    mix.location = (-360, 180)
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 1
    mix.inputs[2].default_value = (*mul, 1)
    tree.links.new(tex.outputs[0], mix.inputs[1])
    tree.links.new(mix.outputs[0], bs.inputs["Base Color"])
    bs.inputs["Roughness"].default_value = rough
    if alpha:
        tree.links.new(tex.outputs[1], bs.inputs["Alpha"])
    if name == "Skin":
        bs.inputs["Subsurface Weight"].default_value = 0.135
        bs.inputs["Subsurface Scale"].default_value = 0.003
        bs.inputs["Specular IOR Level"].default_value = 0.28
        bump = n.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = 0.00012
        bump.inputs["Strength"].default_value = 0.18
        tree.links.new(tex.outputs[0], bump.inputs["Height"])
        tree.links.new(bump.outputs[0], bs.inputs["Normal"])
    if name == "Eyes":
        bs.inputs["Coat Weight"].default_value = 0.55
        bs.inputs["Coat Roughness"].default_value = 0.11
    return m


d = out.parent / "kinetic-assets"
assets = out.parent / "portrait-kit/assets"
find = lambda k: next(assets.rglob(k))
raw, offset = core_points(
    d / "base.obj", [(i, 1) for i in sorted(d.glob("*.target"))], P
)
transfer(body.data, *uvdata(d / "base.obj", "body"))
body.data.materials.append(
    image_mat(
        "Skin",
        find("young_lightskinned_female_diffuse.png"),
        (0.94, 0.796, 0.705),
        0.46,
    )
)
for poly in body.data.polygons:
    if poly.center.z > 1.352 and abs(poly.center.x) < 0.135:
        poly.material_index = len(body.data.materials) - 1
J = lambda name: B[name].head_local.copy()
h = J("head")
for key, name, fn, mul, rough, alpha in [
    ("high-poly", "Eyes", "brown_eye.png", (0.86, 0.85, 0.79), 0.18, False),
    ("eyebrow005", "Brows", "eyebrow005.png", (0.38, 0.28, 0.21), 0.52, True),
    ("eyelashes01", "Lashes", "eyelashes01.png", (0.3, 0.22, 0.21), 0.52, True),
    ("short02", "Hair", "short02_diffuse.png", (0.09, 0.068, 0.059), 0.47, True),
]:
    p, f, uv = fit_proxy(raw, offset, find(key + ".mhclo"))
    p -= np.array(h)
    if name == "Hair":
        p[:, 2] = np.minimum(p[:, 2], 0.12)
    ob = mesh(name, p, f, image_mat(name, find(fn), mul, rough, alpha))
    transfer(ob.data, f, uv)
    ob.parent = head
    if name == "Eyes":
        ob.modifiers.new("Smooth", "SUBSURF").render_levels = 1
mask = empty("Mask grip")
for ob in list(head.children):
    if ob.name in ["Porcelain"] + [
        "Trim.%03d" % k for k in (54, 55, 56, 61, 62, 63, 68)
    ]:
        ob.parent = mask
        if ob.name == "Porcelain":
            wall = ob.modifiers.new("Glaze", "SOLIDIFY")
            wall.thickness = 0.003
            wall.offset = 0
            bevel = ob.modifiers.new("Soft edge", "BEVEL")
            bevel.width = 0.00075
            bevel.segments = 3
    elif ob.name in ["Trim.%03d" % k for k in (57, 58, 59, 60, 64, 65, 66, 67)]:
        ob.location.y += 0.081
        ob.location.x += 0.037 * np.sign(ob.data.vertices[0].co.x)
    elif ob.name not in ("Hair", "Brows", "Lashes", "Eyes"):
        ob.location.z += 0.026
mask.scale = (1.077, 1, 1)
# scarf clasp over seam
gold = finish(
    "Gilt trim",
    [(0.25, (0.27, 0.09, 0.011)), (0.75, (0.94, 0.48, 0.135))],
    (0.23, 0.37),
    43,
    390,
    0.00012,
    0.85,
)


def drive(ob, m):
    q = m.to_quaternion()
    ob.rotation_mode = "QUATERNION"
    if ob.rotation_quaternion.dot(q) < 0:
        q.negate()
    ob.rotation_quaternion = q
    ob.location = m.translation
    for k in ("location", "rotation_quaternion"):
        ob.keyframe_insert(data_path=k, frame=frame)


T = Matrix.Translation
Q = lambda ax, deg: Quaternion(Vector(ax), float(np.radians(deg)))
rot = lambda axis, deg: Q(axis, deg).to_matrix().to_4x4()
X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)


def basis4(o, x, y, z):
    q = Matrix([x, y, z]).transposed().to_4x4()
    q.translation = o
    return q


def smooth(u):
    u = float(np.clip(u, 0, 1))
    return u * u * (3 - 2 * u)


def setbone(name, q):
    pose_delta(rig, name, q, frame)


suffix = ".L"
A = J("upperarm01.L")
E = J("lowerarm01.L")
W = J("wrist.L")
index = J("finger2-1.L")
little = J("finger5-1.L")
axis = little - index
along = J("finger3-1.L") - W
hand0 = basis(along, axis.cross(along))
restgrip = basis((-0.28, 0.07, 0.96), (-0.36, 0.93, -0.06)) @ hand0.inverted()
grasp = Vector((0.077, -0.155, -0.151))
# turn and hand lift
pb = rig.pose.bones
shoulder = s.objects["Cap.L"]
bracer = s.objects["Bracer.L"]
sleeve = []
errors = []
for frame in range(1, N + 1):
    s.frame_set(frame)
    S = lambda a, b: smooth((frame - a) / (b - a))
    gather = S(1, 31)
    clamp = S(24, 34)
    pull = S(34, 51)
    aside = S(44, 75)
    lower = S(53, 85)
    look = S(49, 80)
    # head and collar
    setbone("head", Q(Z, 6 - 8 * S(3, 27) + 13 * look) @ Q(X, 7 - 8 * look))
    setbone("neck02", Q(X, 1.7 - 2.3 * look))
    setbone(
        "clavicle.L", Q(Y, -5 * gather + 4 * lower) @ Q(Z, -9 * gather + 10 * lower)
    )
    setbone("shoulder01.L", Q(Y, -6 * gather + 4 * lower))
    b.context.view_layer.update()
    H = pb["head"].matrix @ B["head"].matrix_local.inverted() @ T(h)
    drive(head, H)
    worn = H @ T((0, -0.011, 0))
    if frame == 34:
        initial = worn.copy()
    M = (
        worn
        if frame <= 34
        else initial
        @ T(
            (
                0.208 * aside,
                -0.096 * pull - 0.034 * aside,
                -0.027 * pull - 0.228 * lower,
            )
        )
        @ rot(Z, 24 * aside)
        @ rot(Y, 18 * lower)
        @ rot(X, -12 * pull)
    )
    drive(mask, M)
    goal = M @ grasp
    lead = Vector((0.31, -0.195, 1.02))
    wrist = lead.lerp(goal, gather) + Vector((0.038, -0.125, 0)) * sin(pi * gather)
    desired = M.to_quaternion() @ restgrip
    q0 = basis((0.18, -0.88, -0.44), (-0.96, 0, -0.12)) @ hand0.inverted()
    target = q0.slerp(desired, gather)
    parent = (
        pb["shoulder01.L"].matrix.to_quaternion()
        @ B["shoulder01.L"].matrix_local.to_quaternion().inverted()
    )
    sh = pb["upperarm01.L"].head.copy()
    upper, fore, hand, err = reach(
        E - A,
        W - E,
        parent.inverted() @ (wrist - sh),
        parent.inverted() @ Vector((0.64, -0.24, -1)),
        parent.inverted() @ target,
    )
    errors.append(err)
    setbone("upperarm01.L", upper)
    setbone("upperarm02.L", Quaternion())
    setbone("lowerarm01.L", fore)
    # distribute pronation without moving wrist
    tw = Q(W - E, 32 * gather - 13 * lower)
    setbone("lowerarm02.L", tw)
    setbone("wrist.L", tw.inverted() @ hand)
    for digit in range(2, 6):
        for k, deg in enumerate([8, 13, 8], 1):
            setbone(
                f"finger{digit}-{k}.L",
                Q(
                    axis,
                    deg * (0.57 - 0.46 * gather + 0.40 * clamp)
                    + max(digit - 3, 0) * 2.7,
                ),
            )
    for k, deg in enumerate([12, 20, 18], 1):
        setbone(f"finger1-{k}.L", Q(Z, deg * clamp))
    b.context.view_layer.update()
    el = pb["lowerarm01.L"].head.copy()
    wr = pb["wrist.L"].head.copy()
    down = (el - sh).normalized()
    fore = (wr - el).normalized()
    outer = Vector((0, 1, 0)).cross(-down).normalized()
    other = (-down).cross(outer)
    drive(shoulder, basis4(sh, outer, other, -down))
    drive(
        bracer,
        T(wr - fore * 0.091) @ (-fore).to_track_quat("X", "Z").to_matrix().to_4x4(),
    )
    t, a = np.mgrid[0:1:27j, -2.18:2.18:41j]
    along = 0.055 + 0.187 * t
    center = np.array(sh) + along[:, :, None] * np.array(down)
    across = cos(a)[:, :, None] * np.array(outer) + sin(a)[:, :, None] * np.array(other)
    r = 0.069 + 0.029 * t + 0.008 * t * np.cos(9 * a)
    skirt = (
        center
        + across * r[:, :, None]
        + np.array([0.027, 0.005, -0.128]) * (t * t * (1 - cos(a)) * 0.5)[:, :, None]
    )
    sleeve.append(skirt)
print("max reach error", max(errors), flush=True)

p, f, uv = sheet(sleeve[0])
robe = mesh("Raised sleeve", p, f, b.data.materials["Ground"])
transfer(robe.data, f, uv[f].reshape(-1, 2))
robe.data.materials.append(b.data.materials["Cuff"])
for poly in robe.data.polygons:
    poly.material_index = int(poly.index // 40 > 19)
capture(robe, np.array(sleeve))
robe.modifiers.new("Hem", "SOLIDIFY").thickness = 0.002
# studio
s.world = b.data.worlds.new("Dawn")
s.world.color = (0.165, 0.19, 0.235)


def aim(o, at):
    o.rotation_euler = (Vector(at) - o.location).to_track_quat("-Z", "Y").to_euler()


back = finish(
    "Slate",
    [(0.25, (0.007, 0.017, 0.022)), (0.77, (0.063, 0.117, 0.14))],
    (0.73, 0.87),
    2,
    37,
    0.0001,
)
b.ops.mesh.primitive_plane_add(size=12, location=(0, 1.4, 1), rotation=(pi / 2, 0, 0))
b.context.object.data.materials.append(back)
for loc, energy, size, color in [
    ((-0.65, -1.2, 1.76), 33, 0.72, (1, 0.83, 0.68)),
    ((0.87, -1.05, 1.58), 14, 0.72, (0.69, 0.8, 1)),
    ((0.64, 0.46, 2), 57, 0.48, (0.31, 0.65, 1)),
    ((-0.74, 0.25, 1.57), 34, 0.54, (1, 0.48, 0.23)),
    ((-0.11, -0.61, 1.47), 2, 0.14, (1, 0.94, 0.86)),
]:
    b.ops.object.light_add(type="AREA", location=loc)
    ob = b.context.object
    ob.data.size = size
    ob.data.energy = energy
    ob.data.color = color
    aim(ob, (0, -0.1, 1.48))
b.ops.object.camera_add()
cam = s.camera = b.context.object
for frame, loc, pt, lens in [
    (1, (-0.14, -1.56, 1.5), (0.024, -0.06, 1.36), 60),
    (42, (-0.095, -1.39, 1.51), (0.049, -0.06, 1.41), 64),
    (76, (0.074, -1.2, 1.52), (0.024, -0.09, 1.463), 75),
    (96, (0.097, -1.19, 1.52), (0.016, -0.09, 1.477), 79),
]:
    cam.location = loc
    aim(cam, pt)
    cam.data.lens = lens
    cam.keyframe_insert(data_path="location", frame=frame)
    cam.keyframe_insert(data_path="rotation_euler", frame=frame)
    cam.data.keyframe_insert(data_path="lens", frame=frame)
s.render.engine = "CYCLES"
s.cycles.samples = 24
s.cycles.use_denoising = True
s.cycles.transparent_max_bounces = 18
prefs = b.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "OPTIX"
if any(dev.use for dev in prefs.devices):
    s.cycles.device = "GPU"
s.render.resolution_percentage = 100
s.render.resolution_x = 1440
s.render.resolution_y = 1240
s.frame_set(90)
s.render.filepath = str(out / "portrait.png")
b.ops.file.pack_all()
b.ops.wm.save_as_mainfile(filepath=str(out / "Unveil.blend"), compress=True)
b.ops.render.render(write_still=True)
s.frame_set(49)
s.render.filepath = str(out / "hold.png")
b.ops.render.render(write_still=True)
s.render.resolution_x = 864
s.render.resolution_y = 744
s.cycles.samples = 7
s.render.use_persistent_data = True
s.render.filepath = str(out / "frames" / "f")
b.ops.render.render(animation=True)
