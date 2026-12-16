from pathlib import Path
import sys
import numpy as np
import bpy as b
from mathutils import Vector, Matrix, Quaternion

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.grip_ik import basis, reach, GripProbe
from operators.pose_fit import pose_delta
from operators.mh_surface import split_overlay, clear_film, transfer
from operators.guided_cloth import capture
from operators.freeform import sheet
from operators.finish import finish

b.ops.wm.read_factory_settings(use_empty=True)
out = Path(sys.argv[-1]).resolve()
out.mkdir(exist_ok=True)
s = b.context.scene
s.frame_start = 1
s.frame_end = 96
s.render.fps = 24
with b.data.libraries.load(str(out.parent / "unveil-01/Unveil.blend")) as (
    data,
    assets,
):
    assets.scenes = data.scenes[:1]
source = assets.scenes[0]
for o in list(source.objects):
    if (
        o.type not in ("LIGHT", "CAMERA")
        and o.name not in ("Raised sleeve",)
        and not (o.type == "MESH" and len(o.data.vertices) == 4)
    ):
        s.collection.objects.link(o)
b.data.scenes.remove(source)
s.frame_set(1)
rig = s.objects["Skeleton"]
head = s.objects["Head"]
body = s.objects["Body"]
mask = s.objects["Mask grip"]
eyes = s.objects["Eyes"]
for o in s.objects:
    if o.animation_data:
        o.animation_data_clear()
b.context.view_layer.update()
B = rig.data.bones
J = lambda n: B[n].head_local.copy()
h = J("head")
# Material slots for transparent corneal overlays and opaque iris
uv = np.array([x.uv for x in eyes.data.uv_layers.active.data])
m = eyes.data.materials[0]
n = m.node_tree.nodes
image = next(t.image for t in n if t.type == "TEX_IMAGE")
classes = split_overlay(eyes.data, uv, image)
print("transparent faces", sum(classes), "of", len(classes), flush=True)
eyes.data.materials.append(clear_film("Tear film", reflection=0.075))
eyes.data.polygons.foreach_set("material_index", classes.astype("i"))
bs = n.get("Principled BSDF")
bs.inputs["Coat Weight"].default_value = 0.08
bs.inputs["Roughness"].default_value = 0.34
bs.inputs["Specular IOR Level"].default_value = 0.12
# Gaze in local eyelid space
P = np.array([v.co for v in eyes.data.vertices])
eyes.shape_key_add(name="Eyes rest")
gaze = eyes.shape_key_add(name="Look down", from_mix=False)
p = P.copy()
for side in [-1, 1]:
    ids = p[:, 0] * side > 0
    center = (p[ids].min(0) + p[ids].max(0)) * 0.5
    p[ids] = (p[ids] - center) @ np.array(Matrix.Rotation(0.071, 3, "X")).T + center
gaze.data.foreach_set("co", p.astype("f").ravel())
for frame, v in [(1, 0.2), (47, 0.55), (57, 0.9), (65, 1), (69, 0.08), (96, 0.05)]:
    gaze.value = v
    gaze.keyframe_insert(data_path="value", frame=frame)
brows = s.objects["Brows"]
p = np.array([v.co for v in brows.data.vertices])
p[:, 2] = p[:, 2].mean() + 1.38 * (p[:, 2] - p[:, 2].mean()) + 0.001
p[:, 1] -= 0.001
brows.data.vertices.foreach_set("co", p.astype("f").ravel())
brows.data.update()
# shadowed satin skin
skin = b.data.materials["Skin"]
skin.node_tree.nodes.get("Principled BSDF").inputs["Roughness"].default_value = 0.52
# Waist-up held pose
T = Matrix.Translation
X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
Q = lambda v, w: Quaternion(Vector(v), float(np.radians(w)))
rot = lambda v, w: Q(v, w).to_matrix().to_4x4()
A, E, W = map(J, ["upperarm01.L", "lowerarm01.L", "wrist.L"])
axis = J("finger5-1.L") - J("finger2-1.L")
along = J("finger3-1.L") - W
palm = basis(along, axis.cross(along))
hand = basis((-0.32, 0.055, 0.94), (-0.46, 0.87, -0.05)) @ palm.inverted()
grip = Vector((0.073, -0.161, -0.159))
pb = rig.pose.bones


def pose(name, q):
    base = B[name].matrix_local.to_quaternion()
    bone = pb[name]
    bone.rotation_mode = "QUATERNION"
    bone.rotation_quaternion = base.inverted() @ q @ base


def drive(ob, m, frame):
    q = m.to_quaternion()
    ob.rotation_mode = "QUATERNION"
    if ob.rotation_quaternion.dot(q) < 0:
        q.negate()
    ob.rotation_quaternion = q
    ob.location = m.translation
    if frame:
        for k in ("location", "rotation_quaternion"):
            ob.keyframe_insert(data_path=k, frame=frame)


def torso(turn, nod, clav):
    pose("head", Q(Z, turn) @ Q(X, nod))
    pose("neck02", Q(X, 1))
    pose("clavicle.L", Q(Y, -4 * clav) @ Q(Z, -9 * clav))
    pose("shoulder01.L", Q(Y, -6 * clav))
    b.context.view_layer.update()
    return pb["head"].matrix @ B["head"].matrix_local.inverted() @ T(h)


def grasp(target, q, curls):
    parent = (
        pb["shoulder01.L"].matrix.to_quaternion()
        @ B["shoulder01.L"].matrix_local.to_quaternion().inverted()
    )
    sh = pb["upperarm01.L"].head.copy()
    a, bq, c, err = reach(
        E - A,
        W - E,
        parent.inverted() @ (target - sh),
        parent.inverted() @ Vector((0.72, -0.28, -1)),
        parent.inverted() @ q,
    )
    pose("upperarm01.L", a)
    pose("upperarm02.L", Quaternion())
    pose("lowerarm01.L", bq)
    twist = Q(W - E, 23)
    pose("lowerarm02.L", twist)
    pose("wrist.L", twist.inverted() @ c)
    for digit in range(2, 6):
        for i, k in enumerate([14, 26, 18], 1):
            pose(f"finger{digit}-{i}.L", Q(axis, k * curls[digit]))
    for k, amt in enumerate([18, 24, 23], 1):
        pose(f"finger1-{k}.L", Q(Z, amt))
    b.context.view_layer.update()
    return err


H = torso(-8, 4, 1)
M = H @ T((0, -0.012, 0))
drive(mask, M, 0)
b.context.view_layer.update()
probe = GripProbe(list(mask.children), M)


def sample(dist, curls):
    grasp(M @ (grip + Vector((0, dist, 0))), M.to_quaternion() @ hand, curls)


offset, curls = probe.solve(
    body, ".L", sample, [3, 2, 4, 5], Y, gap=0.0011, reach=0.105
)
print("offset and bends", offset, curls, flush=True)
start = M.copy()
sleeve = []
errors = []
for frame in range(1, 97):
    s.frame_set(frame)

    def S(a, b):
        t = np.clip((frame - a) / (b - a), 0.0, 1.0)
        return float(t * t * (3 - 2 * t))

    close = S(6, 21)
    pull = S(23, 44)
    drift = S(32, 66)
    drop = S(43, 81)
    turn = -8 + 19 * S(40, 63) - 23 * S(64, 89)
    H = torso(turn, 4 + 6 * S(42, 65) - 14 * S(64, 87), 1 - 0.62 * drop)
    drive(head, H, frame)
    M = (
        start
        @ T((0.20 * drift, -0.083 * pull - 0.03 * drop, -0.016 * pull - 0.207 * drop))
        @ rot(Z, 32 * drift)
        @ rot(Y, 22 * drop)
        @ rot(X, -10 * drift)
    )
    drive(mask, M, frame)
    wrist = M @ (
        grip
        + Vector(
            (0.032 * (1 - close), offset - 0.087 * (1 - close), -0.053 * (1 - close))
        )
    )
    bend = {k: v * close for k, v in curls.items()}
    err = grasp(wrist, M.to_quaternion() @ hand, bend)
    errors.append(err)
    for bone in pb:
        if bone.name.endswith(".L") or bone.name in ("head", "neck02"):
            bone.keyframe_insert(data_path="rotation_quaternion", frame=frame)
    sh = pb["upperarm01.L"].head.copy()
    el = pb["lowerarm01.L"].head.copy()
    wr = pb["wrist.L"].head.copy()
    down = (el - sh).normalized()
    fore = (wr - el).normalized()
    outer = Vector(Y).cross(-down).normalized()
    other = (-down).cross(outer)
    mat = Matrix([outer, other, -down]).transposed().to_4x4()
    mat.translation = sh
    drive(s.objects["Cap.L"], mat, frame)
    drive(
        s.objects["Bracer.L"],
        T(wr - fore * 0.093) @ (-fore).to_track_quat("X", "Z").to_matrix().to_4x4(),
        frame,
    )
    t, a = np.mgrid[0:1:26j, -2.2:2.2:36j]
    center = np.array(sh) + (0.063 + 0.181 * t[:, :, None]) * np.array(down)
    across = np.cos(a)[:, :, None] * np.array(outer) + np.sin(a)[:, :, None] * np.array(
        other
    )
    sleeve.append(
        center
        + across * (0.071 + 0.035 * t + 0.007 * t * np.cos(7 * a))[:, :, None]
        + np.array([0.02, 0.005, -0.15]) * (t * t * (1 - np.cos(a)) * 0.5)[:, :, None]
    )
print("reach", max(errors), flush=True)
p, f, uv = sheet(sleeve[0])
me = b.data.meshes.new("Sleeve")
me.from_pydata(p.tolist(), [], f.tolist())
me.update()
me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
robe = b.data.objects.new("Silk", me)
s.collection.objects.link(robe)
transfer(me, f, uv[f].reshape(-1, 2))
me.materials.append(b.data.materials["Ground"])
me.materials.append(b.data.materials["Cuff"])
for poly in me.polygons:
    poly.material_index = int(poly.index // 35 > 18)
capture(robe, np.asarray(sleeve))
robe.modifiers.new("Hem", "SOLIDIFY").thickness = 0.002
from math import pi

s.world = b.data.worlds.new("Dawn")
s.world.color = (0.06, 0.078, 0.1)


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
for loc, power, size, color in [
    ((-0.9, -0.91, 1.69), 19, 0.52, (1, 0.76, 0.61)),
    ((0.72, -1.1, 1.44), 4, 0.64, (0.53, 0.77, 1)),
    ((0.52, 0.34, 1.97), 36, 0.44, (0.51, 0.79, 1)),
    ((-0.7, 0.21, 1.66), 8, 0.46, (1, 0.48, 0.21)),
    ((-0.12, -0.72, 1.56), 0.45, 0.09, (1, 0.96, 0.91)),
]:
    b.ops.object.light_add(type="AREA", location=loc)
    ob = b.context.object
    ob.data.energy = power
    ob.data.size = size
    ob.data.color = color
    aim(ob, (0, -0.1, 1.48))
b.ops.object.camera_add()
cam = s.camera = b.context.object
for frame, loc, pt, lens in [
    (1, (0.82, -1.33, 1.52), (0.03, -0.09, 1.414), 65),
    (35, (0.64, -1.3, 1.52), (0.05, -0.12, 1.425), 66),
    (62, (0.14, -1.35, 1.51), (0.08, -0.11, 1.439), 67),
    (92, (-0.25, -1.16, 1.536), (0, -0.12, 1.48), 80),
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
b.ops.wm.save_as_mainfile(filepath=str(out / "AfterRain.blend"), compress=True)
b.ops.render.render(write_still=True)
s.frame_set(35)
s.render.filepath = str(out / "hold.png")
b.ops.render.render(write_still=True)
s.render.resolution_x = 864
s.render.resolution_y = 744
s.cycles.samples = 7
s.render.use_persistent_data = True
s.render.filepath = str(out / "frames" / "f")
b.ops.render.render(animation=True)
