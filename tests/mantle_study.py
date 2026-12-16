import sys
from pathlib import Path
import numpy as np
import bpy as b
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.surface_panels import panels
from operators import surface_fields as sf
from operators.surface_transport import Surface
from operators.freeform import sweep, path
from operators.finish import finish

b.ops.wm.read_factory_settings(use_empty=True)
out = Path(sys.argv[-1]).resolve()
out.mkdir()
s = b.context.scene
sin, cos, pi, L = np.sin, np.cos, np.pi, np.linspace


def mat(name, a, c, rough, metal):
    return finish(name, [(0.25, a), (0.76, c)], rough, 8, 210, 0.0008, metal)


gold = mat(
    "Chased gold", (0.245, 0.082, 0.019), (0.82, 0.485, 0.146), (0.22, 0.39), 0.91
)
pale = mat("Electrum", (0.42, 0.22, 0.066), (0.97, 0.72, 0.34), (0.21, 0.33), 0.92)
blue = mat(
    "Midnight lacquer", (0.003, 0.009, 0.02), (0.019, 0.077, 0.125), (0.22, 0.39), 0.62
)
teal = mat("Kingfisher", (0.003, 0.047, 0.061), (0.03, 0.29, 0.278), (0.18, 0.33), 0.54)
jade = mat("Jade", (0.002, 0.071, 0.073), (0.044, 0.44, 0.318), (0.11, 0.21), 0.19)
dark = mat(
    "Burnished iron", (0.006, 0.005, 0.008), (0.05, 0.03, 0.02), (0.33, 0.55), 0.66
)
cloth = mat("Indigo", (0.002, 0.003, 0.006), (0.018, 0.022, 0.03), (0.61, 0.85), 0)
inlay = blue.copy()
sf.layer(inlay, "aw_wash", color=(0.002, 0.004, 0.009), roughness=0.48)
sf.layer(inlay, "aw_gilt", color=(0.68, 0.34, 0.072), roughness=0.31, metallic=0.93)


def mesh(name, p, f, ms, grp=None):
    m = b.data.meshes.new(name)
    m.from_pydata(p.tolist(), [], list(map(tuple, f)))
    m.update()
    for material in ms:
        m.materials.append(material)
    m.polygons.foreach_set(
        "use_smooth", np.ones(len(f), bool) if grp is None else grp != 2
    )
    if grp is not None:
        m.polygons.foreach_set("material_index", grp.astype("i"))
    ob = b.data.objects.new(name, m)
    s.collection.objects.link(ob)
    return ob


def wire(p, w, m=gold):
    return mesh("Filigree", *sweep(p, w, w), [m])


def stone(p, r, m):
    b.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=18, location=p)
    o = b.context.object
    o.scale = r
    o.data.materials.append(m)
    b.ops.object.shade_smooth()


def polar(a, r, z):
    return np.column_stack([r * sin(a), -r * cos(a), z])


def hood(a, t, h=0):
    r = 0.48 + 0.86 * sin(1.55 * t) + h
    z = 3.13 - 1.46 * t + 0.215 * t * sin(a) ** 2 + 0.048 * cos(2 * a) * (1 - t)
    return polar(a, r, z)


a = L(-1.79, 1.79, 301)


def ros(a, t):
    band = np.exp(-(((t - 0.889) / 0.035) ** 2))
    return band * (0.009 + 0.008 * cos(64 * a)) + 0.018 * np.exp(
        -(((t - 0.075) / 0.037) ** 2)
    )


p, f, g, uv = next(
    panels(a, L(0, 1, 125), hood, thickness=0.049, relief=ros, reverse=True)
)
cap = mesh("Crown", p, f, [inlay, dark, gold], g)
u, t = uv.T
front = f[g == 0]
n = len(p) // 2
fields = sf.measure(p[:n], front)
net = Surface(p[:n], front)
pig = net.diffuse(net.area * sf.field_range(fields["valley"], 0.1, 3), 9)
gilt = np.exp(-(((t - 0.89 - 0.019 * sin(64 * u)) / 0.006) ** 2)) + np.exp(
    -(((t - 0.89 + 0.019 * sin(64 * u)) / 0.006) ** 2)
)
sf.publish(
    cap, dict(wash=np.tile(np.clip(pig / net.area, 0, 1), 2), gilt=np.minimum(1, gilt))
)
for v, w, m in [
    (0, 0.034, gold),
    (0.053, 0.013, pale),
    (0.099, 0.009, gold),
    (0.833, 0.014, gold),
    (0.945, 0.014, pale),
    (0.995, 0.034, gold),
]:
    wire(hood(a, np.full_like(a, v), 0.053), w, m)
for i in range(-17, 18):
    stone(hood(i * 0.09817, 0.89, 0.062)[0], (0.013,) * 3, pale)
for sign in [-1, 1]:
    tt = L(0.01, 1, 86)
    wire(hood(np.full_like(tt, sign * 1.785), tt, 0.048), 0.027)
    for k in range(5):

        def feather(u, v, h):
            angle = sign * (0.10 + 0.055 * k + (1.55 - 0.13 * k) * v)
            mid = 0.503 + 0.065 * k - (0.356 - 0.095 * k) * v + 0.057 * sin(pi * v)
            width = 0.003 + (0.067 - 0.005 * k) * sin(pi * v) ** 0.77
            return hood(
                angle,
                mid + u * width,
                0.056 + k * 0.012 + 0.075 * sin(pi * v) + h + 0.045 * v**5,
            )

        # du points down; dv moves toward the wingtip
        p, f, g, uv = next(
            panels(
                L(-1, 1, 17),
                L(0, 1, 78),
                feather,
                thickness=0.014,
                reverse=sign < 0,
                relief=lambda u, v: 0.032 * (1 - abs(u)) * sin(pi * v),
            )
        )
        mesh("Pinion", p, f, [teal if k % 2 == 0 else blue, dark, gold], g)
        v = L(0.004, 0.996, 100)
        for u in [-1, 1]:
            wire(feather(v * 0 + u, v, 0.014), 0.008, gold)
        wire(
            feather(v * 0, v, 0.015 + 0.032 * sin(pi * v)),
            0.0065 * sin(pi * v) + 0.001,
            pale,
        )
    for k in range(3):
        v = L(0, 1, 100)
        ang = sign * (0.10 + (0.21 + k * 0.22) * v + 0.052 * sin(pi * v))
        t = 0.445 - 0.29 * v + 0.031 * k * sin(pi * v)
        wire(hood(ang, t, 0.076), 0.006 + 0.024 * sin(pi * v) ** 0.75, gold)
        stone(hood(ang[-1], t[-1], 0.076)[0], (0.024,) * 3, pale)
    th = L(0, pi * 2.75, 124)
    rad = L(0.133, 0.003, 124)
    wire(
        hood(sign * (1.34 + rad * cos(th)), 0.43 + rad * sin(th), 0.072),
        L(0.02, 0.005, 124),
    )
# central lotus medallion
for size, w, m in [(0.29, 0.029, dark), (0.254, 0.024, gold), (0.199, 0.015, pale)]:
    q = L(0, 2 * pi, 170)
    r = size * (1 + 0.095 * cos(8 * q))
    wire(hood(r * sin(q), 0.505 + r * 0.74 * cos(q), 0.192), w, m)
for q in np.arange(16) * pi / 8:
    stone(hood(0.252 * sin(q), 0.505 + 0.187 * cos(q), 0.213)[0], (0.022,) * 3, pale)
stone(hood(0, 0.51, 0.163)[0], (0.268, 0.091, 0.295), dark)
stone(hood(0, 0.51, 0.234)[0], (0.187, 0.087, 0.205), jade)
for rad, w, m in [(0.19, 0.016, gold), (0.167, 0.006, pale)]:
    q = L(0, 2 * pi, 160)
    wire(hood(rad * sin(q), 0.51 + rad * 0.61 * cos(q), 0.255), w, m)


# articulated skirt
def backing(a, t, h):
    return polar(a, 1.206 - 0.299 * t + h, 1.968 - 1.57 * t + 0.22 * sin(a) ** 2)


mesh(
    "Backing",
    *next(
        panels(
            L(-1.715, 1.715, 95), L(0, 1, 15), backing, thickness=0.037, reverse=True
        )
    )[:2],
    [cloth],
)
for row in range(4):
    for idx in range(-5, 6):
        mid = (idx + 0.24 * (-1) ** row) * 0.305

        def scale(u, v, h):
            ang = mid + u * 0.151
            R = 1.224 - 0.074 * row + 0.089 * v + 0.025 * (1 - u * u) + h
            z = 1.913 - 0.349 * row - 0.593 * v + 0.22 * sin(ang) ** 2
            return polar(ang, R, z)

        def end(u):
            return 0.994 - 0.237 * (np.sqrt(0.018 + u * u) - 0.134) - 0.055 * u**6

        def crest(u, v):
            return (
                0.018 * np.exp(-14 * u * u) * v
                + 0.006 * cos(4 * pi * u) * sin(pi * v) ** 2
            )

        p, f, g, uv = next(
            panels(
                L(-1, 1, 35),
                L(0, 1, 49),
                scale,
                trim=lambda u, v: end(u) - v,
                thickness=0.021,
                relief=crest,
                reverse=True,
            )
        )
        ob = mesh("Lamella %d %d" % (row, idx), p, f, [inlay, dark, gold], g)
        u, v = uv.T
        lines = np.exp(-(((end(u) - v - 0.074) / 0.019) ** 2)) + np.exp(
            -(((abs(u) - 0.891) / 0.048) ** 2)
        )
        sf.publish(ob, dict(wash=np.clip(1 - v * 1.6, 0, 1), gilt=np.clip(lines, 0, 1)))
        u = L(-1, 1, 60)
        wire(scale(u, end(u), 0.023 + crest(u, end(u))), 0.009, gold)
        v = L(0.413, 0.892, 39)
        wire(
            scale(v * 0, v, 0.021 + crest(v * 0, v)),
            0.008 * sin(L(0, pi, 39)) + 0.001,
            pale,
        )
        for side in [-1, 1]:
            stone(scale(side * 0.64, 0.482, 0.024)[0], (0.017,) * 3, gold)
b.ops.mesh.primitive_plane_add(size=200, location=(0, 0, 0.213))
b.context.object.data.materials.append(cloth)
s.world = b.data.worlds.new("Gallery")
s.world.color = (0.105, 0.13, 0.17)


def aim(o, at=(0, -0.54, 1.748)):
    o.rotation_euler = (Vector(at) - o.location).to_track_quat("-Z", "Y").to_euler()


for loc, power, size, col in [
    ((-3, -4, 5), 565, 2.7, (1, 0.85, 0.63)),
    ((1, 1, 5), 790, 2.1, (0.47, 0.81, 1)),
    ((4, -2, 3), 260, 2, (0.6, 0.8, 1)),
    ((-3, 2, 2.5), 320, 1.5, (1, 0.52, 0.24)),
    ((0, -5, 1.3), 90, 3, (1, 0.84, 0.68)),
]:
    b.ops.object.light_add(type="AREA", location=loc)
    o = b.context.object
    aim(o)
    o.data.energy = power
    o.data.size = size
    o.data.color = col
b.ops.object.camera_add(location=(2.85, -9, 4.6))
s.camera = b.context.object
aim(s.camera)
s.camera.data.type = "ORTHO"
s.camera.data.ortho_scale = 3.84
s.render.engine = "CYCLES"
s.cycles.samples = 28
s.cycles.use_denoising = True
prefs = b.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "OPTIX"
if any(dev.use for dev in prefs.devices):
    s.cycles.device = "GPU"
s.render.resolution_x = 1440
s.render.resolution_y = 1440
s.render.resolution_percentage = 100
for name in ["mantle", "side", "detail"]:
    if name == "side":
        s.camera.location = (8, -3.6, 3)
        aim(s.camera)
    if name == "detail":
        s.camera.location = (-2, -7, 3.2)
        aim(s.camera, (0, -1.23, 1.98))
        s.camera.data.ortho_scale = 1.92
    s.render.filepath = str(out / (name + ".png"))
    if name == "mantle":
        b.ops.wm.save_as_mainfile(filepath=str(out / "Mantle.blend"), compress=True)
    b.ops.render.render(write_still=True)
