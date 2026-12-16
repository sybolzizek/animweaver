from pathlib import Path
import sys, math
import numpy as np
import bpy as b
from mathutils import Vector, Quaternion, Matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.mh_core import build_core
from operators.pose_fit import pose_delta, bulge, radial_envelope
from operators.freeform import sweep, sheet
from operators.finish import finish
from operators.surface_fields import field_range as ramp, publish, layer
from operators.surface_patches import skin

b.ops.wm.read_factory_settings(use_empty=True)
out = Path(sys.argv[-1]).resolve()
out.mkdir(exist_ok=True)
d = out.parent / "kinetic-assets"
s = b.context.scene
s.frame_start = 1
s.frame_end = 72
s.render.fps = 24
body, rig = build_core(d, [(i.name, 1) for i in sorted(d.glob("*.target"))])


def mat(name, a, c, m, r):
    return finish(
        name, [(0.22, a), (0.79, c)], (r - 0.06, r + 0.07), 32, 450, 0.00022, m
    )


navy = mat("Compression knit", (0.009, 0.015, 0.026), (0.046, 0.085, 0.124), 0.10, 0.49)
gold = mat("Warm alloy", (0.26, 0.117, 0.025), (0.97, 0.61, 0.203), 0.88, 0.27)
jade = mat("Petrol lacquer", (0.002, 0.022, 0.035), (0.017, 0.227, 0.222), 0.66, 0.27)
black = mat("Graphite", (0.003, 0.005, 0.012), (0.03, 0.034, 0.046), 0.58, 0.33)
P = np.array([v.co for v in body.data.vertices])
x, y, z = P.T
X = abs(x)
stripe = lambda q, w: np.exp(-((q / w) ** 2))
chev = z - 1.123 - 0.66 * X
fabric = np.maximum.reduce(
    [
        ramp(-z, -0.921, -0.887) * ramp(z, 0.62, 0.66),
        ramp(X, 0.431, 0.458),
        ramp(z, 1.394, 1.433),
        ramp(z, 0.24, 0.186),
    ]
)
panel = ramp(chev, 0.022, 0.038) * ramp(chev, 0.155, 0.13) * ramp(X, 0.24, 0.18)
piping = np.maximum.reduce(
    [
        stripe(chev - 0.026, 0.012) * ramp(z, 1.35, 1.3),
        stripe(z - 0.904, 0.013),
        stripe(X - 0.44, 0.008) * ramp(z, 0.91, 1.01),
        stripe(z - 0.185, 0.01),
    ]
)
publish(body, dict(trim=fabric, panel=panel, thread=piping))
layer(navy, "aw_trim", color=(0.006, 0.009, 0.014), roughness=0.38)
layer(navy, "aw_panel", color=(0.009, 0.141, 0.145), metallic=0.43)
layer(navy, "aw_thread", color=(0.63, 0.302, 0.058), metallic=0.77)
body.data.materials.append(navy)
body.shape_key_add(name="Rest")
sub = body.modifiers.new("Surface", "SUBSURF")
sub.levels = 1
sub.render_levels = 1
B = rig.data.bones


def joint(n):
    return B[n].head_local.copy()


keys = {}
for suffix, j in [(".L", 1), (".R", -1)]:
    shoulder = joint("upperarm01" + suffix)
    elbow = joint("lowerarm01" + suffix)
    for name, delta in [
        (
            "Flex",
            bulge(
                P,
                shoulder,
                elbow,
                center=0.55,
                radius=0.081,
                amount=0.009,
                side=(0, -1, 0),
            ),
        ),
        (
            "Cap",
            bulge(
                P,
                shoulder - Vector((j * 0.034, 0, -0.014)),
                elbow,
                center=0.28,
                width=0.21,
                radius=0.098,
                amount=0.011,
                side=(j, 0, 0.6),
            ),
        ),
    ]:
        key = body.shape_key_add(name=name + suffix, from_mix=False)
        key.data.foreach_set("co", (P + delta).astype("f").ravel())
        keys[name + suffix] = key
Q = lambda axis, deg: Quaternion(Vector(axis).normalized(), math.radians(deg))


def rot(n, axis, deg):
    pose_delta(rig, n, Q(axis, deg), frame)


for frame, raise_, reach, grip, turn, look in [
    (1, 0, 0, 0.12, -10, -9),
    (12, 0.06, 0.13, 0.15, -6, 6),
    (24, 0.53, 0.79, 0.88, 5, 17),
    (36, 1, 1, 1, 14, 13),
    (43, 0.97, 0.73, 0.92, 15, 9),
    (57, 0.35, 0.19, 0.28, 2, -8),
    (68, 0.025, 0.02, 0.12, -8, -10),
    (72, 0, 0, 0.12, -10, -9),
]:
    for i, w in [(1, 0.4), (2, 0.32), (3, 0.18), (4, 0.10)]:
        rot("spine0" + str(i), (0, 0, 1), turn * w)
    rot("head", (0, 0, 1), look)
    rot("neck02", (1, 0, 0), 4 - 10 * raise_)
    for suffix, j in [(".L", 1), (".R", -1)]:
        lift = raise_ if j == 1 else 0.08 * raise_
        curl = grip if j == 1 else 0.18
        bend = reach if j == 1 else 0.15 * reach
        clav = (
            Q((0, 0, 1), j * 4 * lift)
            @ Q((0, 1, 0), -j * 10 * lift)
            @ Q((1, 0, 0), -5 * lift)
        )
        scap = Q((0, 1, 0), -j * 14 * lift) @ Q((1, 0, 0), -5 * lift)
        pose_delta(rig, "clavicle" + suffix, clav, frame)
        pose_delta(rig, "shoulder01" + suffix, scap, frame)
        upper = joint("lowerarm01" + suffix) - joint("upperarm01" + suffix)
        fore = joint("wrist" + suffix) - joint("lowerarm01" + suffix)
        angle = math.radians(14 + 91 * lift)
        u = Vector(
            (j * math.sin(angle), -0.07 - 0.28 * lift, -math.cos(angle))
        ).normalized()
        fwd = Vector((0, -1, 0))
        hinge = (fwd - u * fwd.dot(u)).normalized()
        target = (
            math.cos(math.radians(12 + 79 * bend)) * u
            + math.sin(math.radians(12 + 79 * bend)) * hinge
        )
        swing = upper.rotation_difference(u)
        twist = (swing @ (upper.cross(fore))).rotation_difference(u.cross(hinge))
        hum = twist @ swing
        pose_delta(rig, "upperarm01" + suffix, (clav @ scap).inverted() @ hum, frame)
        pose_delta(
            rig,
            "lowerarm01" + suffix,
            fore.rotation_difference(hum.inverted() @ target),
            frame,
        )
        rot("lowerarm02" + suffix, fore, j * (9 - 32 * bend))
        axis = joint("finger5-1" + suffix) - joint("finger2-1" + suffix)
        rot("wrist" + suffix, axis, j * (5 - 12 * bend))
        for finger in range(2, 6):
            for segment, ang in enumerate([63, 82, 48], 1):
                rot(f"finger{finger}-{segment}" + suffix, axis, j * ang * curl)
        for i, amt in enumerate([18, 27, 19], 1):
            rot(f"finger1-{i}" + suffix, (0, 0, 1), j * amt * curl)
        for name, mix in [("Flex", bend), ("Cap", lift)]:
            k = keys[name + suffix]
            k.value = mix
            k.keyframe_insert(data_path="value", frame=frame)


def mesh(name, p, f, m):
    me = b.data.meshes.new(name)
    me.from_pydata(p.tolist(), [], list(map(tuple, f)))
    me.update()
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    ob = b.data.objects.new(name, me)
    s.collection.objects.link(ob)
    me.materials.append(m)
    return ob


L, cos, sin, pi = np.linspace, np.cos, np.sin, np.pi
# Smoked training visor, mounted at head.
head = joint("head")
u, v = np.mgrid[-1:1:65j, -1:1:17j]
P0 = np.stack(
    [
        0.097 * sin(u * 1.4),
        head.y - 0.123 * cos(u * 1.4),
        1.524 + 0.029 * v * (1 - 0.28 * u * u) + 0.013 * u * u,
    ],
    2,
)
p, f, _ = sheet(P0)
visor = mesh("Glass", p, f, black)
visor.modifiers.new("Lip", "SOLIDIFY").thickness = 0.004
headparts = [visor]
for k in [0, -1]:
    headparts.append(mesh("Seal", *sweep(P0[:, k], 0.002, 0.002), gold))


def anchor(name):
    e = b.data.objects.new(name, None)
    s.collection.objects.link(e)
    e.rotation_mode = "QUATERNION"
    return e


mask = anchor("Head mount")
for ob in headparts:
    ob.parent = mask
pivot = anchor("Shoulder mount")
samples = []


def drive(o, m):
    o.matrix_world = m
    for k in ["location", "rotation_quaternion"]:
        o.keyframe_insert(data_path=k, frame=frame)


def evaluated(o):
    ev = o.evaluated_get(b.context.evaluated_depsgraph_get())
    a = np.empty(len(ev.data.vertices) * 3, "f")
    ev.data.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


for frame in range(1, 73):
    s.frame_set(frame)
    pb = rig.pose.bones
    drive(mask, pb["head"].matrix @ B["head"].matrix_local.inverted())
    origin = pb["upperarm01.L"].head
    axis = (origin - pb["lowerarm01.L"].head).normalized()
    right = Vector((0, 1, 0)).cross(axis).normalized()
    forward = axis.cross(right)
    M = Matrix([right, forward, axis]).transposed().to_4x4()
    M.translation = origin
    drive(pivot, M)
    if frame % 4 == 1 or frame == 72:
        cloud = (evaluated(body) - np.array(origin)) @ np.array(M.to_3x3())
        samples.append(
            cloud[(np.hypot(*cloud[:, :2].T) < 0.118) & (cloud[:, 0] > -0.016)]
        )
levels = L(-0.19, 0.067, 60)
angles = L(-1.61, 1.61, 91)
env = radial_envelope(
    samples,
    levels,
    angles,
    dz=0.012,
    da=0.14,
    minimum=(0.062 + 0.026 * ramp(levels, -0.135, -0.035))[:, None],
    clearance=0.009,
)
for _ in range(8):
    pad = np.pad(env, 1, mode="edge")
    env = np.maximum(
        env, (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]) * 0.25
    )


def sample(a, z):
    i = np.clip(np.searchsorted(levels, z) - 1, 0, len(levels) - 2)
    j = np.clip(np.searchsorted(angles, a) - 1, 0, len(angles) - 2)
    t = np.clip((z - levels[i]) / (levels[1] - levels[0]), 0, 1)
    w = np.clip((a - angles[j]) / (angles[1] - angles[0]), 0, 1)
    return sum(
        env[i + k, j + l] * (t if k else 1 - t) * (w if l else 1 - w)
        for k in [0, 1]
        for l in [0, 1]
    )


plates = []
for j, (low, high) in enumerate(
    [(-0.174, -0.124), (-0.12, -0.078), (-0.074, -0.033), (-0.029, 0.055)]
):
    a, t = np.meshgrid(L(-1.58, 1.58, 119), L(0, 1, 29), indexing="ij")
    z = low + (high - low) * t + 0.012 * (1 - cos(3 * a)) * 0.5
    r = (
        sample(a, z)
        + 0.004
        + 0.003 * cos(10 * a) * sin(pi * t) ** 2
        + 0.003 * sin(pi * t)
    )
    grid = np.stack([r * cos(a), r * sin(a), z], axis=2)
    p, f, _ = sheet(grid)
    tri = np.vstack([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
    # radially extruded shell
    from operators.surface_patches import shell_topology

    faces, g = shell_topology(tri, len(p))
    inner = p - 0.004 * np.c_[cos(a.ravel()), sin(a.ravel()), np.zeros(a.size)]
    ob = mesh("Cuff", np.vstack([p, inner]), faces, jade if j % 2 else black)
    ob.parent = pivot
    plates.append(ob)
    for line in [grid[:, 0], grid[:, -1], grid[0], grid[-1]]:
        wire = mesh("Rim", *sweep(line, 0.00165, 0.00165), gold)
        wire.parent = pivot
    for n in [-1, 1]:
        line = grid[np.arange(119), np.round(14 + 6 * n * sin(a[:, 0] * 6)).astype(int)]
        wire = mesh("Inlay", *sweep(line, 0.00087, 0.00087), gold)
        wire.parent = pivot
s.frame_set(1)
b.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -0.002))
b.context.object.data.materials.append(
    mat("Studio", (0.008, 0.012, 0.019), (0.024, 0.038, 0.053), 0.08, 0.68)
)
s.world = b.data.worlds.new("World")
s.world.color = (0.22, 0.25, 0.29)


def aim(o, at):
    o.rotation_euler = (Vector(at) - o.location).to_track_quat("-Z", "Y").to_euler()


for loc, power, size, col in [
    ((-1.4, -2.1, 2.7), 126, 1.8, (0.96, 0.84, 0.71)),
    ((1, 1.3, 2.3), 180, 1.3, (0.43, 0.76, 1)),
    ((1.6, -1.7, 1.8), 65, 1.5, (1, 0.8, 0.63)),
    ((-1, 1, 1.4), 65, 1, (1, 0.52, 0.24)),
]:
    b.ops.object.light_add(type="AREA", location=loc)
    o = b.context.object
    aim(o, (0, 0, 1))
    o.data.energy = power
    o.data.size = size
    o.data.color = col
b.ops.object.camera_add(location=(1.54, -4.6, 1.75))
cam = s.camera = b.context.object
cam.data.type = "ORTHO"
cam.data.ortho_scale = 1.91
aim(cam, (0.042, 0, 0.83))
s.render.engine = "CYCLES"
s.cycles.samples = 14
s.cycles.use_denoising = True
prefs = b.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "OPTIX"
if any(dev.use for dev in prefs.devices):
    s.cycles.device = "GPU"
s.render.resolution_percentage = 100
s.render.resolution_x = 1050
s.render.resolution_y = 1330
s.frame_set(24)
s.render.filepath = str(out / "body.png")
b.ops.wm.save_as_mainfile(filepath=str(out / "Kinetic.blend"), compress=True)
b.ops.render.render(write_still=True)
for name, loc, n in [
    ("front", (0.6, -3, 1.57), 13),
    ("back", (1.2, 3, 1.78), 32),
    ("profile", (3, -0.4, 1.77), 20),
]:
    s.frame_set(n)
    cam.location = loc
    cam.data.ortho_scale = 0.95
    aim(cam, (0.164, 0, 1.25))
    s.render.resolution_x = 1100
    s.render.resolution_y = 1000
    s.render.filepath = str(out / (name + ".png"))
    b.ops.render.render(write_still=True)
cam.location = (1.54, -4.6, 1.75)
cam.data.ortho_scale = 1.91
aim(cam, (0.042, 0, 0.83))
s.render.resolution_x = 640
s.render.resolution_y = 800
s.cycles.samples = 5
s.render.use_persistent_data = True
s.render.filepath = str(out / "frames" / "f")
b.ops.render.render(animation=True)
