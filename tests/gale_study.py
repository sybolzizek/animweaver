"""Articulated costume, 96 frames. Run in Blender with -- output_dir."""

import sys, math
from pathlib import Path
import numpy as np
import bpy as b
from mathutils import Vector, Matrix, Quaternion

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.mh_core import build_core
from operators.pose_fit import pose_delta, bulge
from operators.costume_bind import bind, attach
from operators.surface_fields import field_range as ramp
from operators.freeform import loft, sheet, sweep
from operators.finish import finish
from operators.guided_cloth import capture, drape
from operators.surface_patches import shell_topology

b.ops.wm.read_factory_settings(use_empty=True)
out = Path(sys.argv[-1]).resolve()
out.mkdir(exist_ok=True)
s = b.context.scene
N = 96
s.frame_start = 1
s.frame_end = N
s.render.fps = 24
d = out.parent / "kinetic-assets"
body, rig = build_core(d, [(i.name, 1) for i in sorted(d.glob("*.target"))])
B = rig.data.bones
joint = lambda name: B[name].head_local.copy()
P = np.array([v.co for v in body.data.vertices])
body.shape_key_add(name="Basis")
body.modifiers.new("Smooth", "SUBSURF").render_levels = 1
L, pi, cos, sin = np.linspace, np.pi, np.cos, np.sin


def mat(name, a, c, metal=0, rough=0.43):
    return finish(
        name,
        [(0.2, a), (0.8, c)],
        (rough - 0.068, rough + 0.08),
        22,
        460,
        0.00021,
        metal,
    )


ink = mat("Indigo", (0.004, 0.007, 0.014), (0.022, 0.046, 0.069), 0.16)
black = mat("Glove", (0.006, 0.005, 0.008), (0.028, 0.021, 0.017))
gold = mat("Gilt", (0.26, 0.094, 0.014), (0.91, 0.57, 0.207), 0.87, 0.28)
jade = mat("Enamel", (0.002, 0.028, 0.039), (0.021, 0.26, 0.227), 0.56, 0.28)
red = mat("Wine", (0.056, 0.002, 0.005), (0.36, 0.017, 0.012))
ivory = mat("Ivory", (0.45, 0.354, 0.202), (0.94, 0.799, 0.626), 0.15, 0.32)
body.data.materials.append(black)
with b.data.libraries.load(str(out.parent / "clasp-01/Clasp.blend")) as (src, dst):
    dst.materials = ["Ground", "Lapel", "Cuff", "Mantle"]
silk, lapel, cuff, mantle = dst.materials
sides = [(1, ".L"), (-1, ".R")]
Q = lambda axis, deg: Quaternion(Vector(axis).normalized(), float(np.radians(deg)))


def delta(name, q):
    pose_delta(rig, name, q, frame)


def mesh(name, p, f, m, uv=None):
    me = b.data.meshes.new(name)
    me.from_pydata(p.tolist(), [], list(map(tuple, f)))
    me.update()
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    if uv is not None:
        me.uv_layers.new().data.foreach_set("uv", uv[np.asarray(f)].astype("f").ravel())
    o = b.data.objects.new(name, me)
    s.collection.objects.link(o)
    me.materials.append(m)
    return o


def tube(pts, w, m, name="Trim"):
    return mesh(name, *sweep(pts, w, w), m)


def ring(R, z, ry=None):
    a = L(0, 2 * pi, 100)
    return np.c_[R * sin(a), -(R if ry is None else ry) * cos(a), a * 0 + z]


def lathe(name, rows, m):
    return mesh(
        name, *loft(np.array([ring(r, z, ry)[:-1] for r, ry, z in rows]), True), m
    )


def anchor(name):
    o = b.data.objects.new(name, None)
    s.collection.objects.link(o)
    o.rotation_mode = "QUATERNION"
    return o


def drive(o, M):
    q = M.to_quaternion()
    if o.rotation_quaternion.dot(q) < 0:
        q.negate()
    o.location = M.translation
    o.rotation_quaternion = q
    for key in ["location", "rotation_quaternion"]:
        o.keyframe_insert(data_path=key, frame=frame)


def mount(o, root):
    o.parent = root
    return o


def clothmesh(label, frames, material, wrap=True):
    m, n = frames.shape[1:3]
    v = np.arange(n + int(wrap)) % n
    a = np.arange(m * n).reshape(m, n)[:, v]
    f = np.stack([a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]], axis=-1).reshape(
        -1, 4
    )
    obj = mesh(label, frames[0].reshape(-1, 3), f, material)
    uv = np.stack(np.meshgrid(L(0, 1, m), L(0, 1, len(v)), indexing="ij"), -1)
    loops = np.stack([uv[:-1, :-1], uv[1:, :-1], uv[1:, 1:], uv[:-1, 1:]], axis=2)
    obj.data.uv_layers.new().data.foreach_set("uv", loops.astype("f").ravel())
    obj.data.materials.append(cuff)
    for poly in obj.data.polygons:
        if poly.index // (len(v) - 1) >= int(0.78 * (m - 1)):
            poly.material_index = 1
    capture(obj, frames)
    sub = obj.modifiers.new("Smooth", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 2
    mod = obj.modifiers.new("Weave", "SOLIDIFY")
    mod.thickness = 0.002
    return obj


# Rest-space garment and cross collar
def torso(o):
    z = np.array([v.co.z for v in o.data.vertices])
    a = ramp(z, 0.925, 1.13)
    c = ramp(z, 1.096, 1.28)
    bind(o, rig, {"root": 1 - a, "spine03": a - c, "spine01": c})


def jacket(t, a, off=0):
    rx = np.interp(
        t, [0, 0.25, 0.58, 0.83, 0.91, 1], [0.166, 0.14, 0.174, 0.202, 0.182, 0.081]
    )
    ry = np.interp(
        t, [0, 0.25, 0.56, 0.78, 0.91, 1], [0.132, 0.125, 0.144, 0.153, 0.13, 0.079]
    )
    return np.stack(
        [(rx + off) * sin(a), -0.013 - (ry + off) * cos(a), 0.868 + 0.521 * t], -1
    )


t, a = np.meshgrid(L(0, 1, 46), L(-pi, pi, 96), indexing="ij")
p, f, uv = sheet(jacket(t, a))
torso(mesh("Doublet", p, f, silk, uv))
for side in [-1, 1]:
    u, t = np.mgrid[0:1:17j, 0:1:68j]
    a = side * (1.13 * t**2 - 0.86 * (1 - t)) + (u - 0.5) * 0.43
    p, f, uv = sheet(jacket(t, a, 0.007 + 0.004 * side))
    o = mesh("Lapel", p, f, lapel, uv * [0.155, 1])
    torso(o)
    o.modifiers.new("Facing", "SOLIDIFY").thickness = 0.003
    for edge in [0, -1]:
        line = jacket(t, a, 0.009 + 0.004 * side)[edge]
        torso(tube(line, 0.002, gold))
belt = anchor("Belt socket")
with b.data.libraries.load(str(out.parent / "clasp-01/Clasp.blend")) as (src, dst):
    dst.objects = [
        n for n in src.objects if n.startswith(("Sash", "Setting", "Wire", "Bead"))
    ]
beltcol = b.data.collections.new("Sash")
for o in dst.objects:
    if o and not o.hide_render:
        beltcol.objects.link(o)
instance = anchor("Clasp")
instance.instance_type = "COLLECTION"
instance.instance_collection = beltcol
instance.parent = belt
instance.scale = (0.305, 0.345, 0.311)
head = anchor("Head")
for ob in [
    lathe(
        "Travel hat",
        [
            (0.266, 0.266, 0.085),
            (0.271, 0.271, 0.095),
            (0.19, 0.19, 0.12),
            (0.056, 0.056, 0.177),
            (0.012, 0.012, 0.182),
        ],
        ink,
    ),
    tube(ring(0.269, 0.094), 0.004, gold),
    tube(ring(0.059, 0.177), 0.005, gold),
]:
    mount(ob, head)
for angle in L(0, 2 * pi, 49)[:-1]:
    r = np.array([0.055, 0.19, 0.269])
    mount(
        tube(
            np.c_[r * sin(angle), -r * cos(angle), [0.179, 0.122, 0.097]], 0.001, gold
        ),
        head,
    )
u, v = np.mgrid[-1:1:55j, 0:1:36j]


def face(u, v):
    r = 0.079 * (0.67 + 0.33 * sin(v * 2.53))
    return np.stack(
        [
            r * sin(1.38 * u),
            -0.113 * cos(1.38 * u)
            - 0.015 * np.exp(-24 * u**2 - ((v - 0.41) / 0.23) ** 2),
            -0.086 + 0.181 * v + 0.039 * u * u * (1 - v),
        ],
        -1,
    )


p, f, uv = sheet(face(u, v))
mount(mesh("Porcelain", p, f, ivory), head)
for j, side in sides:
    t = L(0, 1, 32)
    for shift, m, w in [(0, ink, 0.009), (0.093, red, 0.002), (-0.087, gold, 0.002)]:
        mount(
            tube(
                face(j * (0.1 + 0.75 * t), 0.535 + 0.14 * t * t + shift)
                - [0, 0.001, 0],
                0.0005 + w * sin(pi * t),
                m,
            ),
            head,
        )
    for off in [0, 0.013]:
        mount(
            tube(
                np.array(
                    [
                        [j * (0.19 + off), -0.15, 0.098],
                        [j * (0.19 + off), -0.15, -0.048 + off * 3],
                    ]
                ),
                0.002,
                red,
            ),
            head,
        )
        mount(
            tube(
                np.array(
                    [
                        [j * (0.19 + off), -0.15, -0.044 + off * 3],
                        [j * (0.19 + off), -0.15, -0.056 + off * 3],
                    ]
                ),
                0.005,
                gold,
            ),
            head,
        )
t = L(-1, 1, 24)
mount(tube(face(0.33 * t, 0.23 + 0.037 * t * t) - [0, 0.001, 0], 0.0014, ink), head)
for z in [1.358, 1.38, 1.397]:
    torso(tube(ring(0.086, z, 0.101) - [0, 0.024, 0], 0.015, red))
# Segmented caps have front, lateral and posterior coverage.
caps = {}
bracers = {}
flex = {}
for j, side in sides:
    caps[j] = anchor("Cap" + side)
    bracers[j] = anchor("Bracer" + side)
    shoulder = joint("upperarm01" + side)
    elbow = joint("lowerarm01" + side)
    key = body.shape_key_add(name="Flex" + side, from_mix=False)
    key.data.foreach_set(
        "co",
        (P + bulge(P, shoulder, elbow, radius=0.081, amount=0.008, side=(0, -1, 0)))
        .astype("f")
        .ravel(),
    )
    flex[j] = key
    for k in range(4):
        a, t = np.meshgrid(L(-1.79, 1.79, 95), L(0, 1, 23), indexing="ij")
        z = 0.064 - k * 0.053 - 0.050 * t + 0.011 * cos(5 * a) * (0.45 + 0.55 * t)
        r = 0.108 - 0.009 * k + 0.009 * t + 0.004 * cos(10 * a) * sin(t * pi) ** 2
        if k == 0:
            r -= 0.033 * (1 - t) ** 2
        surface = np.stack([r * cos(a), r * sin(a), z], -1)
        p, f, uv = sheet(surface)
        tri = np.vstack([f[:, [0, 2, 1]], f[:, [0, 3, 2]]])
        faces, groups = shell_topology(tri, len(p))
        inner = p - 0.004 * np.c_[cos(a.ravel()), sin(a.ravel()), a.ravel() * 0]
        ob = mount(
            mesh(
                "Scale" + side,
                np.vstack([p, inner]),
                faces,
                jade if k % 2 == 0 else ink,
            ),
            caps[j],
        )
        for line in [surface[:, 0], surface[:, -1], surface[0], surface[-1]]:
            mount(tube(line, 0.0022, gold), caps[j])
        for sign in [-1, 1]:
            line = surface[
                np.arange(95), np.round(11 + 6 * sign * sin(a[:, 0] * 5)).astype(int)
            ]
            mount(tube(line, 0.0012, gold), caps[j])
    with b.data.libraries.load(str(out.parent / "bracer-01/Bracer.blend")) as (
        src,
        dst,
    ):
        dst.objects = [
            n for n in src.objects if n.startswith(("Plate", "Binding", "Lining"))
        ]
    col = b.data.collections.new("Vambrace" + side)
    for o in dst.objects:
        col.objects.link(o)
    ins = anchor("Metal" + side)
    ins.instance_type = "COLLECTION"
    ins.instance_collection = col
    ins.parent = bracers[j]
    ins.scale = (0.045, 0.061, 0.061)
    foot = joint("foot" + side)
    shoe = lathe(
        "Boot",
        [
            (0.057, 0.125, -0.063),
            (0.059, 0.124, -0.039),
            (0.052, 0.102, -0.002),
            (0.044, 0.058, 0.036),
        ],
        ink,
    )
    shoe.location = foot + Vector((0, -0.041, 0))
    b.context.view_layer.update()
    attach(shoe, rig, "foot" + side)
    sole = tube(
        ring(0.058, -0.044, 0.124) + np.array(foot) + [0, -0.041, 0], 0.003, gold
    )
    attach(sole, rig, "foot" + side)
# Block, side step, counter-turn, sink and recover
beats = np.array(
    [
        [1, 0, 0.038, -12, 22, 18, 18, 21, 0],
        [12, -0.063, 0.107, -29, 39, 26, 58, 48, 0],
        [21, -0.062, 0.133, -37, 58, 21, 83, 62, 0.37],
        [31, 0.052, 0.153, 4, 95, 45, 27, 90, 1],
        [42, 0.139, 0.126, 34, 109, 68, 12, 66, 1],
        [49, 0.154, 0.16, 39, 85, 66, 36, 53, 1],
        [60, 0.068, 0.189, -15, 38, 98, 85, 18, 1],
        [69, 0.013, 0.171, -28, 34, 91, 73, 25, 1],
        [82, -0.011, 0.086, -4, 48, 38, 42, 25, 1],
        [96, 0.015, 0.06, 4, 25, 20, 17, 18, 1],
    ]
)


def values(frame):
    i = min(len(beats) - 2, np.searchsorted(beats[:, 0], frame, side="right") - 1)
    q = beats[i]
    r = beats[i + 1]
    t = (frame - q[0]) / (r[0] - q[0])
    return (q + (r - q) * t * t * (3 - 2 * t))[1:]


def leg(side, offset, step):
    hip = joint("upperleg01" + side)
    knee = joint("lowerleg01" + side)
    ankle = joint("foot" + side)
    d = ankle + step - hip - offset
    direction = d.normalized()
    a, bone = (knee - hip).length, (ankle - knee).length
    l = min(d.length, a + bone - 0.0001)
    k = (a * a + l * l - bone * bone) / (2 * l)
    pole = Vector((0.13 if side == ".L" else -0.13, -1, 0))
    pole = (pole - direction * direction.dot(pole)).normalized()
    solved = direction * k + pole * math.sqrt(max(0, a * a - k * k))
    up = (knee - hip).rotation_difference(solved)
    low = (ankle - knee).rotation_difference(d - solved)
    delta("upperleg01" + side, up)
    delta("lowerleg01" + side, up.inverted() @ low)
    delta("foot" + side, low.inverted())


for frame in range(1, N + 1):
    shift, dip, turn, la, ra, lb, rb, travel = values(frame)
    offset = Vector((shift, 0.042 * dip / 0.19, -dip))
    root = rig.pose.bones["root"]
    root.location = B["root"].matrix_local.to_quaternion().inverted() @ offset
    root.keyframe_insert(data_path="location", frame=frame)
    for i, w in enumerate([0.31, 0.25, 0.21, 0.14, 0.09], 1):
        delta("spine0" + str(i), Q((0, 0, 1), turn * w) @ Q((1, 0, 0), -dip * 48 * w))
    delta("neck02", Q((1, 0, 0), dip * 22))
    delta("head", Q((0, 0, 1), 0.35 * turn))
    for j, side in sides:
        step = (
            Vector((0.143 * travel, -0.118 * travel, 0.093 * sin(pi * travel)))
            if j == 1
            else Vector((0, 0, 0))
        )
        leg(side, offset, step)
        lift, bend = (la, lb) if j == 1 else (ra, rb)
        clav = Q((0, 1, 0), -j * 0.104 * lift)
        scap = Q((0, 1, 0), -j * 0.14 * lift) @ Q((1, 0, 0), -0.063 * lift)
        delta("clavicle" + side, clav)
        delta("shoulder01" + side, scap)
        upper = joint("lowerarm01" + side) - joint("upperarm01" + side)
        fore = joint("wrist" + side) - joint("lowerarm01" + side)
        theta = math.radians(lift)
        u = Vector(
            (j * sin(theta), -0.16 - 0.38 * sin(theta), -cos(theta))
        ).normalized()
        front = Vector((0, -1, 0))
        hinge = (front - u * front.dot(u)).normalized()
        phi = math.radians(bend)
        target = cos(phi) * u + sin(phi) * hinge
        swing = upper.rotation_difference(u)
        hum = (swing @ (upper.cross(fore))).rotation_difference(u.cross(hinge)) @ swing
        delta("upperarm01" + side, (clav @ scap).inverted() @ hum)
        delta("lowerarm01" + side, fore.rotation_difference(hum.inverted() @ Vector(target)))
        delta("lowerarm02" + side, Q(fore, j * (10 - 0.34 * bend)))
        flex[j].value = bend / 95
        flex[j].keyframe_insert(data_path="value", frame=frame)
        axis = joint("finger5-1" + side) - joint("finger2-1" + side)
        for digit in range(2, 6):
            for k, angle in enumerate([52, 72, 38], 1):
                delta(
                    f"finger{digit}-{k}" + side,
                    Q(axis, j * angle * (0.18 + 0.009 * bend)),
                )


def socket(pos, X, Y, Z):
    m = Matrix([X, Y, Z]).transposed().to_4x4()
    m.translation = pos
    return m


skirt = []
legs = []
tail = []
sleeves = {1: [], -1: []}
obstacles = {1: [], -1: []}
for frame in range(1, N + 1):
    s.frame_set(frame)
    pb = rig.pose.bones

    def at(n):
        return pb[n].head.copy()

    drive(
        head,
        pb["head"].matrix
        @ B["head"].matrix_local.inverted()
        @ Matrix.Translation(joint("head")),
    )
    waist = joint("root") + at("root") - joint("root") + Vector((0, -0.066, 0.094))
    drive(belt, Matrix.Translation(waist))
    t, a = np.meshgrid(L(0, 1, 25), L(0, 2 * pi, 60, endpoint=False), indexing="ij")
    rad = 0.154 + 0.226 * t + 0.021 * t * cos(18 * a + t * 2)
    skirt.append(
        np.array(waist)
        + np.stack(
            [rad * sin(a), -0.83 * rad * cos(a), -0.755 * t + 0.023 * t * cos(6 * a)],
            -1,
        )
    )
    t, w = np.meshgrid(L(0, 1, 25), L(-1, 1, 7), indexing="ij")
    tail.append(
        np.array(waist)
        + np.stack([0.058 + 0.031 * w + 0.067 * t, -0.157 - 0.22 * t, -0.64 * t], -1)
    )
    coll = []
    for j, side in sides:
        A = at("upperleg01" + side)
        K = at("lowerleg01" + side)
        F = at("foot" + side)
        coll.extend([np.r_[A, K, 0.096], np.r_[K, F, 0.068]])
        sh = at("upperarm01" + side)
        el = at("lowerarm01" + side)
        wr = at("wrist" + side)
        down = (el - sh).normalized()
        fore = (wr - el).normalized()
        fy = (
            pb["spine01"].matrix.to_quaternion()
            @ B["spine01"].matrix_local.to_quaternion().inverted()
            @ Vector((0, 1, 0))
        )
        outer = fy.cross(-down).normalized() * j
        other = (-down).cross(outer)
        drive(caps[j], socket(sh, outer, other, -down))
        drive(
            bracers[j],
            Matrix.Translation(wr - fore * 0.082)
            @ (-fore).to_track_quat("X", "Z").to_matrix().to_4x4(),
        )
        t, a = np.meshgrid(L(0, 1, 19), L(0, 2 * pi, 32, endpoint=False), indexing="ij")
        along = (t * 0.31)[:, :, None]
        center = (
            np.array(sh)
            + np.minimum(along, (el - sh).length) * np.array(down)
            + np.maximum(along - (el - sh).length, 0) * np.array(fore)
        )
        # arched sleeve with extra fabric on underside
        across = (
            np.array(outer)[None, None, :] * cos(a)[:, :, None]
            + np.array(other)[None, None, :] * sin(a)[:, :, None]
        )
        radius = 0.078 + 0.036 * t + 0.009 * sin(8 * a) * t
        fold = (1 - cos(a)) * 0.5
        guide = (
            center
            + across * radius[:, :, None]
            + np.array([j * 0.056, 0, -0.21]) * ((t**1.5) * fold)[:, :, None]
        )
        sleeves[j].append(guide)
        obstacles[j].append(
            [
                np.r_[sh, el, 0.070],
                np.r_[el, wr, 0.056],
                np.r_[waist, at("neck01"), 0.158],
            ]
        )
    legs.append(coll)
s.frame_set(1)


def bake(name, g, pins, m, coll, follow, wrap=True):
    data = drape(
        g,
        pins,
        capsules=coll,
        drag=5.2,
        follow=follow,
        wrap=wrap,
        steps=5,
        iterations=7,
    )
    print(
        "cloth",
        name,
        np.max(abs(data - np.asarray(g))),
        data[:, :, :, 2].min(),
        flush=True,
    )
    return clothmesh(name, data, m, wrap)


t = L(0, 1, 25)[:, None]
bake("Skirt", skirt, ramp(t, 0.133, 0.038), silk, legs, 32)
bake("Sash tail", tail, ramp(t, 0.13, 0.025), red, legs, 58, False)
for j in (1, -1):
    t, a = np.meshgrid(L(0, 1, 19), L(0, 2 * pi, 32, endpoint=False), indexing="ij")
    weights = np.maximum(ramp(t, 0.35, 0.19), ramp(cos(a), 0.16, 0.72))
    bake("Sleeve" + str(j), sleeves[j], weights, silk, obstacles[j], 90)
b.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -0.002))
b.context.object.data.materials.append(
    mat("Slate", (0.009, 0.018, 0.032), (0.036, 0.058, 0.078), 0.12, 0.55)
)
s.world = b.data.worlds.new("Studio")
s.world.color = (0.17, 0.213, 0.28)


def aim(o, pt):
    o.rotation_euler = (Vector(pt) - o.location).to_track_quat("-Z", "Y").to_euler()


for loc, power, size, col in [
    ((-1.6, -2, 2.7), 166, 1.6, (1, 0.8, 0.58)),
    ((1, 1, 2.8), 234, 1.4, (0.38, 0.78, 1)),
    ((1.8, -2, 1.3), 80, 1.3, (0.77, 0.86, 1)),
    ((-1, 1, 0.8), 85, 0.85, (1, 0.42, 0.16)),
]:
    b.ops.object.light_add(type="AREA", location=loc)
    o = b.context.object
    aim(o, (0, 0, 0.9))
    o.data.energy = power
    o.data.size = size
    o.data.color = col
b.ops.object.camera_add(location=(0.55, -4, 1.71))
cam = s.camera = b.context.object
cam.data.type = "ORTHO"
cam.data.ortho_scale = 2.02
aim(cam, (0.08, -0.05, 0.838))
s.render.engine = "CYCLES"
s.cycles.samples = 16
s.cycles.use_denoising = True
prefs = b.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "OPTIX"
if any(dev.use for dev in prefs.devices):
    s.cycles.device = "GPU"
s.render.resolution_percentage = 100
s.render.resolution_x = 1280
s.render.resolution_y = 1440
s.frame_set(42)
s.render.filepath = str(out / "reach.png")
b.ops.wm.save_as_mainfile(filepath=str(out / "Gale.blend"), compress=True)
b.ops.render.render(write_still=True)
s.frame_set(61)
s.render.filepath = str(out / "counter.png")
b.ops.render.render(write_still=True)
s.render.resolution_x = 800
s.render.resolution_y = 900
s.cycles.samples = 7
s.render.use_persistent_data = True
s.render.filepath = str(out / "frames" / "f")
b.ops.render.render(animation=True)


