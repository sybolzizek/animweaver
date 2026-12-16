import sys
from pathlib import Path
import bpy as b
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators import surface_fields as sf
from operators.freeform import loft, path, sweep
from operators.finish import finish
from operators.tailoring import collision_surface

out = Path(sys.argv[-1]).resolve()
out.mkdir()
b.ops.wm.read_factory_settings(use_empty=True)
s = b.context.scene
base = finish(
    "Cast bronze",
    [(0.26, (0.07, 0.025, 0.009)), (0.74, (0.44, 0.204, 0.064))],
    (0.31, 0.53),
    6,
    190,
    0.002,
    0.91,
)
aged = base.copy()
aged.name = "Bronze | recesses and relief"
sf.layer(
    aged,
    "aw_patina",
    color=(0.022, 0.145, 0.118),
    roughness=0.79,
    metallic=0.11,
    scale=14,
)
sf.layer(
    aged,
    "aw_polish",
    color=(0.81, 0.452, 0.145),
    roughness=0.245,
    metallic=0.98,
    scale=23,
)
parts = []
verts = []
faces = []


def add(pair):
    p, f = pair
    offset = len(verts)
    verts.extend(p.tolist())
    faces.extend([tuple(offset + i for i in face) for face in f])


def group(name):
    m = b.data.meshes.new(name)
    m.from_pydata(verts, [], faces)
    m.update()
    m.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    o = b.data.objects.new(name, m)
    s.collection.objects.link(o)
    m.materials.append(base)
    parts.append(o)
    verts.clear()
    faces.clear()


def turn(profile, n=160, center=(0, 0, 0)):
    a = np.arange(n) * 2 * np.pi / n
    rings = []
    for r, z, *amp in profile:
        if amp:
            r = r + amp[0] * (0.5 + 0.5 * np.cos(16 * a)) ** 0.6
        rings.append(np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)] + center)
    add(loft(rings, True))


turn(
    [
        (0.1, 0.005),
        (0.62, 0.005),
        (0.68, 0.025),
        (0.68, 0.06),
        (0.65, 0.08),
        (0.603, 0.095),
        (0.586, 0.145),
        (0.58, 0.22),
        (0.62, 0.26),
        (0.67, 0.27),
        (0.68, 0.295),
        (0.67, 0.32),
        (0.59, 0.34),
        (0.12, 0.34),
    ]
)
group("Foot")
body = [(0.09, 0.30), (0.51, 0.30)]
for t in np.linspace(0, 1, 42):
    body.append(
        (0.55 + 0.54 * np.sin(1.85 * t), 0.315 + 0.66 * t, 0.066 * np.sin(t * np.pi))
    )
turn(
    body
    + [
        (1.072, 0.995),
        (1.08, 1.035),
        (1.05, 1.055),
        (0.967, 1.10),
        (0.90, 1.17),
        (0.88, 1.225),
        (0.91, 1.25),
        (0.99, 1.26),
        (1.015, 1.29),
        (1.01, 1.32),
        (0.97, 1.34),
        (0.82, 1.34),
        (0.807, 1.313),
        (0.80, 1.17),
        (0.94, 0.95),
        (0.94, 0.78),
        (0.87, 0.61),
        (0.56, 0.445),
        (0.09, 0.445),
    ]
)
group("Lotus bowl")
for r, z, w in [
    (1.08, 1.015, 0.023),
    (0.91, 1.156, 0.018),
    (0.895, 1.214, 0.016),
    (0.86, 1.356, 0.034),
    (0.606, 0.19, 0.019),
]:
    turn(
        [
            (r - w, z - w),
            (r, z - w),
            (r + w, z - 0.5 * w),
            (r + w, z + 0.5 * w),
            (r, z + w),
            (r - w, z + w),
            (r - w, z - 0.85 * w),
        ]
    )
for a in np.arange(64) * np.pi / 32:
    turn(
        [(0.034 * np.cos(t), 0.034 * np.sin(t)) for t in np.linspace(-1.43, 1.43, 9)],
        12,
        (0.975 * np.cos(a), 0.975 * np.sin(a), 1.102),
    )
group("Pearled rim")
for sign in [-1, 1]:
    p = path(
        [
            (sign * x, 0, z)
            for x, z in [
                (0.99, 0.77),
                (1.19, 0.9),
                (1.35, 1.23),
                (1.54, 1.48),
                (1.59, 1.66),
                (1.5, 1.765),
                (1.33, 1.74),
                (1.13, 1.47),
                (0.95, 1.295),
            ]
        ],
        88,
    )
    for y, w in [(0, 0.079), (-0.075, 0.018), (0.075, 0.018)]:
        add(sweep(p + [0, y, 0], w * 1.14, w, axis=(0, 1, 0)))
    q = path(
        [
            (sign * x, 0, z)
            for x, z in [
                (1.56, 1.46),
                (1.69, 1.53),
                (1.77, 1.44),
                (1.71, 1.34),
                (1.635, 1.39),
                (1.67, 1.431),
            ]
        ],
        40,
    )
    add(sweep(q, np.linspace(0.066, 0.024, 40), np.linspace(0.06, 0.023, 40)))
group("Scroll ears")
t = np.linspace(0, 1, 38)
r = 0.84 * np.cos(1.345 * t)
z = 1.36 + 0.51 * np.sin(1.345 * t)
for a in np.arange(20) * np.pi / 10:
    for sign in [-1, 1]:
        theta = a + sign * t * 0.7854
        add(sweep(np.c_[r * np.cos(theta), r * np.sin(theta), z], 0.022, 0.022))
group("Pierced cover")
turn(
    [
        (0.05, 1.815),
        (0.225, 1.815),
        (0.254, 1.846),
        (0.25, 1.87),
        (0.21, 1.89),
        (0.155, 1.90),
        (0.13, 1.93),
        (0.135, 1.96),
        (0.18, 1.97),
        (0.19, 1.995),
        (0.177, 2.02),
        (0.126, 2.04),
        (0.16, 2.12, 0.026),
        (0.156, 2.18, 0.026),
        (0.084, 2.27, 0.015),
        (0.009, 2.36),
    ]
)
group("Bud")
b.context.view_layer.update()
for obj in parts:
    p, f = sf.snapshot(obj)
    data = sf.measure(p, f)
    ray = sf.probes(
        p,
        data["normal"],
        collision_surface([obj]),
        others=collision_surface([o for o in parts if o != obj]),
        radius=0.122,
        samples=10,
    )
    ramp = sf.field_range
    pat = np.clip(
        0.83 * ramp(data["valley"], 0.28, 7)
        + 0.82 * ramp(ray["contact_distance"], 0.063, 0.002)
        + 1.35 * ray["occlusion"],
        0,
        1,
    )
    shine = ramp(data["ridge"], 1.35, 13) * (1 - pat) ** 2
    sf.publish(
        obj,
        dict(
            patina=pat,
            polish=shine,
            occlusion=ray["occlusion"],
            curvature=data["curvature"],
        ),
    )
    print(obj.name, len(p), pat.mean(), shine.mean(), flush=True)
b.ops.mesh.primitive_plane_add(size=200)
b.context.object.data.materials.append(
    finish(
        "Slate",
        [(0.2, (0.009, 0.013, 0.018)), (0.8, (0.038, 0.05, 0.062))],
        (0.54, 0.76),
        2,
        72,
        0.006,
    )
)
s.world = b.data.worlds.new("Studio")
s.world.color = (0.145, 0.167, 0.196)


def aim(o):
    o.rotation_euler = (
        (Vector((0, 0, 1.13)) - o.location).to_track_quat("-Z", "Y").to_euler()
    )


for loc, size, power, col in [
    ((-3, -3, 5), 3, 510, (1, 0.81, 0.62)),
    ((2, 2, 4), 2.5, 720, (0.56, 0.78, 1)),
    ((4, -3, 1.9), 2, 170, (1, 0.88, 0.73)),
    ((-3, 2, 2), 1.6, 220, (1, 0.51, 0.22)),
]:
    b.ops.object.light_add(type="AREA", location=loc)
    o = b.context.object
    aim(o)
    o.data.size = size
    o.data.energy = power
    o.data.color = col
b.ops.object.camera_add(location=(2.5, -10, 4.1))
s.camera = b.context.object
aim(s.camera)
s.camera.data.lens = 94
s.render.engine = "CYCLES"
s.cycles.samples = 32
s.cycles.use_denoising = True
prefs = b.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "OPTIX"
if any(d.use for d in prefs.devices):
    s.cycles.device = "GPU"
s.render.resolution_x = 1600
s.render.resolution_y = 1140
s.render.resolution_percentage = 100
base.use_fake_user = True
for m, name in [(base, "cast"), (aged, "aged")]:
    for obj in parts:
        obj.data.materials[0] = m
    s.render.filepath = str(out / (name + ".png"))
    if m == aged:
        b.ops.wm.save_as_mainfile(filepath=str(out / "Censer.blend"), compress=True)
    b.ops.render.render(write_still=True)
