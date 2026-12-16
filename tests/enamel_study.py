import sys
from pathlib import Path
import numpy as np
import bpy as b
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.surface_patches import cut, skin, bend
from operators.finish import finish
from operators import surface_fields as sf

b.ops.wm.read_factory_settings(use_empty=True)
out = Path(sys.argv[-1]).resolve()
out.mkdir()
s = b.context.scene


def mat(name, a, c, rough, metal=0):
    return finish(name, [(0.28, a), (0.73, c)], rough, 12, 195, 0.0016, metal)


iron = mat("Oxides", (0.028, 0.008, 0.003), (0.41, 0.112, 0.022), (0.49, 0.86), 0.4)
paint = mat("Petrol blue", (0.004, 0.025, 0.052), (0.014, 0.104, 0.141), (0.18, 0.32))
cream = mat("Ivory", (0.58, 0.465, 0.267), (0.99, 0.903, 0.638), (0.22, 0.34))
sf.layer(paint, "aw_line", color=(0.92, 0.78, 0.49), roughness=0.29)
metal = mat("Steel", (0.038, 0.029, 0.024), (0.33, 0.235, 0.125), (0.27, 0.58), 0.81)


def block(name, loc, dims, m, width):
    b.ops.mesh.primitive_cube_add(location=loc)
    o = b.context.object
    o.name = name
    o.dimensions = dims
    b.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(m)
    mod = o.modifiers.new("Roundover", "BEVEL")
    mod.width = width
    mod.segments = 6
    return o


block("Steel core", (0, 0, -0.054), (3.24, 2.04, 0.108), iron, 0.048)
block(
    "Charcoal",
    (0, 0, -0.22),
    (100, 100, 0.22),
    mat("Slate", (0.009, 0.011, 0.015), (0.044, 0.05, 0.051), (0.6, 0.86)),
    0.02,
)
x, y = np.meshgrid(np.linspace(-1.6, 1.6, 513), np.linspace(-1, 1, 321))
x, y = x.ravel(), y.ravel()
p = np.c_[x, y, np.zeros_like(x)]
i = np.arange(len(p)).reshape(-1, 513)[:-1, :-1].ravel()
f = np.vstack([np.c_[i, i + 1, i + 513], np.c_[i + 1, i + 514, i + 513]])
rng = np.random.default_rng(10)


def noise(freq):
    a = rng.uniform(0, 6.28, 10)
    return sum(np.sin(freq * (x * np.cos(t) + y * np.sin(t)) + t * 4) for t in a) / 3


def rect(x, y):
    a, b = abs(x) - 1.355, abs(y) - 0.755
    return np.hypot(np.maximum(0, a), np.maximum(0, b)) + np.minimum(
        np.maximum(a, b), 0
    )


d = rect(x, y)
line = np.maximum(
    sf.field_range(abs(d - 0.135), 0.019, 0.011),
    sf.field_range(abs(d - 0.086), 0.007, 0.002),
)
rough = noise(47) * 0.012 + noise(142) * 0.006 + noise(290) * 0.003
field = 0.216 - d + rough + noise(15) * 0.019
keys = []


def panel(patch, name, hinge=None):
    v, t, kind = skin(patch.points, patch.faces, 0.009, gap=0.001)
    m = b.data.meshes.new(name)
    m.from_pydata(v.tolist(), [], t.tolist())
    m.update()
    o = b.data.objects.new(name, m)
    s.collection.objects.link(o)
    for material in [paint, iron, cream]:
        m.materials.append(material)
    m.polygons.foreach_set("material_index", kind.astype("i"))
    sf.publish(o, dict(line=np.tile(patch.sample(line), 2)))
    if hinge:
        q = bend(v, *hinge)
        o.shape_key_add(name="Basis")
        key = o.shape_key_add(name="Lift", from_mix=False)
        key.data.foreach_set("co", q.astype("f").ravel())
        keys.append(key)


for k, (cx, cy, w, h, angle) in enumerate(
    [
        (0.80, -0.765, 0.252, 0.145, -0.51),
        (1.14, -0.676, 0.12, 0.143, 1.04),
        (0.456, -0.87, 0.119, 0.077, -2.22),
        (-1.15, 0.724, 0.178, 0.117, 2.44),
        (-1.34, 0.485, 0.119, 0.15, -1.85),
        (-0.98, -0.72, 0.082, 0.091, -0.64),
        (1.403, 0.41, 0.101, 0.137, 1.15),
    ]
):
    u, v = np.cos(angle), np.sin(angle)
    a = (x - cx) * u + (y - cy) * v
    c = (y - cy) * u - (x - cx) * v
    dist = (1 - np.hypot(a / w, c / h)) * min(w, h) + rough + 0.009 * np.sin(38 * c)
    field = np.minimum(field, -dist - 0.021)
    idx = np.flatnonzero((dist > 0)[f].any(1))
    chips = cut(p, f[idx], np.minimum(dist - 0.005, 0.209 - d))
    patch = max(chips, key=lambda r: len(r.faces))
    panel(
        patch,
        "Shard %02d" % k,
        ((cx - 0.06 * w * u, cy - 0.06 * w * v, 0), (u, v, 0), (0, 0, 1), w * 1.07),
    )
for j, patch in enumerate(cut(p, f, field)):
    if len(patch.faces) > 14:
        panel(patch, "Enamel %02d" % j)
b.ops.object.text_add(location=(0, 0, 0.0102))
o = b.context.object
o.data.body = "27"
o.data.font = b.data.fonts.load("C:/Windows/Fonts/georgiab.ttf")
o.data.align_x = "CENTER"
o.data.align_y = "CENTER"
o.data.size = 1.61
o.data.extrude = 0.001
o.data.bevel_depth = 0.001
o.data.materials.append(cream)
o.data.resolution_u = 20
b.ops.object.convert(target="MESH")
for sign in (-1, 1):
    X = sign * 1.212
    b.ops.mesh.primitive_torus_add(
        major_radius=0.096, minor_radius=0.012, location=(X, 0, 0.017)
    )
    b.context.object.data.materials.append(iron)
    b.ops.mesh.primitive_uv_sphere_add(
        segments=48, ring_count=22, radius=0.084, location=(X, 0, 0.015)
    )
    screw = b.context.object
    screw.scale.z = 0.43
    screw.data.materials.append(metal)
    b.ops.object.shade_smooth()
    slot = block("slot", (X, 0, 0.055), (0.157, 0.018, 0.045), metal, 0.002)
    slot.rotation_euler.z = sign * 0.61
    mod = screw.modifiers.new("Drive", "BOOLEAN")
    mod.object = slot
    mod.operation = "DIFFERENCE"
    slot.hide_render = True
    slot.hide_set(True)
s.world = b.data.worlds.new("Studio")
s.world.color = (0.18, 0.19, 0.22)


def aim(o, at=(0, 0, 0)):
    o.rotation_euler = (Vector(at) - o.location).to_track_quat("-Z", "Y").to_euler()


for loc, power, size, col in [
    ((-3, 1, 1.45), 330, 1.3, (1, 0.79, 0.57)),
    ((1.6, 3, 2), 165, 2.1, (0.55, 0.79, 1)),
    ((0, -3, 3), 92, 3, (1, 0.93, 0.8)),
]:
    b.ops.object.light_add(type="AREA", location=loc)
    o = b.context.object
    aim(o)
    o.data.energy = power
    o.data.size = size
    o.data.color = col
b.ops.object.camera_add(location=(0.64, -2, 6))
s.camera = b.context.object
aim(s.camera)
s.camera.data.type = "ORTHO"
s.camera.data.ortho_scale = 3.87
s.render.engine = "CYCLES"
s.cycles.samples = 24
s.cycles.use_denoising = True
prefs = b.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "OPTIX"
if any(dev.use for dev in prefs.devices):
    s.cycles.device = "GPU"
s.render.resolution_x = 1500
s.render.resolution_y = 1000
s.render.resolution_percentage = 100
for name, state in [("plate", 1), ("flat", 0), ("lift", 1)]:
    if name == "flat":
        s.camera.location = (2.25, -3.25, 1.36)
        aim(s.camera, (0.825, -0.71, 0.048))
        s.camera.data.ortho_scale = 1.13
    for key in keys:
        key.value = state
    s.render.filepath = str(out / (name + ".png"))
    if name == "plate":
        b.ops.wm.save_as_mainfile(filepath=str(out / "Enamel.blend"), compress=True)
    b.ops.render.render(write_still=True)
