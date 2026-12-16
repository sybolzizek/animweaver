"""Blender background study. Supply a new output directory after --."""

import sys
from pathlib import Path
import bpy as b
from mathutils import Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.freeform import sheet

out = Path(sys.argv[-1]).resolve()
out.mkdir()
rng = np.random.default_rng(128)
sin, cos, pi = np.sin, np.cos, np.pi


def point(obj, target):
    obj.rotation_euler = (
        (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()
    )


def setup(cam, target, width, bg):
    global s
    b.ops.wm.read_factory_settings(use_empty=True)
    s = b.context.scene
    s.render.engine = "CYCLES"
    s.cycles.samples = 24
    s.cycles.use_denoising = True
    s.cycles.max_bounces = 4
    s.cycles_curves.shape = "THICK"
    prefs = b.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    s.cycles.device = "GPU" if any(d.use for d in prefs.devices) else "CPU"
    s.render.resolution_x = 1440
    s.render.resolution_y = 960
    s.render.resolution_percentage = 100
    s.world = b.data.worlds.new("Sky")
    s.world.color = bg
    b.ops.object.camera_add(location=cam)
    c = s.camera = b.context.object
    point(c, target)
    c.data.type = "ORTHO"
    c.data.ortho_scale = width
    for loc, power, size, color in [
        ((-3, -3, 6), 480, 4, (0.82, 0.92, 1)),
        ((2, 4, 3), 850, 2, (1, 0.73, 0.44)),
    ]:
        b.ops.object.light_add(type="AREA", location=loc)
        lamp = b.context.object
        lamp.data.energy = power
        lamp.data.size = size
        lamp.data.color = color
        point(lamp, target)


def save(name):
    s.render.filepath = "//" + name + ".png"
    b.ops.wm.save_as_mainfile(filepath=str(out / (name + ".blend")), compress=True)
    b.ops.render.render(write_still=True)


def material(name, color, rough=0.5, metal=0):
    m = b.data.materials.new(name)
    m.use_nodes = True
    bs = m.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Metallic"].default_value = metal
    if color is None:
        att = m.node_tree.nodes.new("ShaderNodeAttribute")
        att.attribute_name = "Pigment"
        m.node_tree.links.new(att.outputs[0], bs.inputs[0])
    else:
        bs.inputs[0].default_value = (*color, 1)
    return m


def obj(name, data, mat):
    o = b.data.objects.new(name, data)
    s.collection.objects.link(o)
    data.materials.append(mat)
    return o


def strands(name, p, r, color):
    h = b.data.hair_curves.new(name)
    h.add_curves([p.shape[1]] * len(p))
    h.attributes["position"].data.foreach_set("vector", p.astype("f").ravel())
    h.attributes.new("radius", "FLOAT", "POINT").data.foreach_set(
        "value", np.broadcast_to(r, p.shape[:2]).astype("f").ravel()
    )
    return obj(name, h, material(name, color, 0.53))


def patch(name, grid, colors, rough, metal, thickness):
    v, f, uv = sheet(grid)
    mesh = b.data.meshes.new(name)
    mesh.from_pydata(v.tolist(), [], f.tolist())
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    mesh.uv_layers.new().data.foreach_set("uv", uv[f].astype("f").ravel())
    rgba = np.column_stack([colors.reshape(-1, 3), np.ones(len(v))])
    mesh.color_attributes.new(
        name="Pigment", type="FLOAT_COLOR", domain="POINT"
    ).data.foreach_set("color", rgba.astype("f").ravel())
    mat = material(name, None, rough, metal)
    bs = mat.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Sheen Weight"].default_value = 0.24
    ob = obj(name, mesh, mat)
    ob.modifiers.new("Edge", "SOLIDIFY").thickness = thickness


def vane():
    setup((0, -1, 8), (0, 0, 0), 5.8, (0.045, 0.065, 0.095))
    b.ops.mesh.primitive_plane_add(size=20, location=(0, 0, -0.22))
    b.context.object.data.materials.append(material("Slate", (0.009, 0.023, 0.032)))

    def axis(t):
        return np.stack(
            [
                4.38 * (t - 0.5),
                2.19 * (t - 0.5) - 0.23 * sin(pi * t),
                0.15 + 0.22 * sin(pi * t),
            ],
            -1,
        )

    t = np.linspace(0, 1, 100)
    strands("Shaft", axis(t)[None], 0.032 * (1 - t**1.8) + 0.002, (0.85, 0.57, 0.24))
    u, v = np.mgrid[0:1:161j, -1:1:39j]
    a = abs(v)
    w = (0.66 + 0.105 * v) * (0.006 + sin(pi * u) ** 0.71) * (1.19 - 0.46 * u)
    for k, side in [(0.17, 1), (0.23, -1), (0.39, -1), (0.62, 1), (0.75, -1)]:
        w *= 1 - 0.23 * np.exp(-(((u - k) / 0.005) ** 2)) * a**5 * (v * side > 0)
    p = axis(0.13 + 0.87 * u + 0.32 * a * w * (1 - u) ** 0.54)
    p += (v * w)[..., None] * [-0.45, 0.89, 0.09]
    p[..., 2] += 0.095 * sin(pi * a) * w - 0.014
    col = np.where(
        (sin(38 * u + 0.55 * a) > 0.53)[..., None],
        [0.005, 0.025, 0.06],
        [0.012, 0.25, 0.56],
    )
    col = np.where((u > 0.81)[..., None], [0.008, 0.031, 0.06], col)
    col = np.where((u > 0.917)[..., None], [0.85, 0.87, 0.73], col)
    col *= (0.65 + 0.32 * a + 0.09 * cos(412 * u))[..., None]
    patch("Vane", p, col, 0.38, 0.28, 0.003)
    save("Vane")


def silk():
    setup((0, -8, 0.65), (0, 0, 0), 5.9, (0.018, 0.024, 0.04))
    u, v = np.mgrid[-1:1:151j, 0:1:89j]
    x = u * (2.05 + 0.38 * v)
    sag = 1 - u**2
    z = 1.58 - 2.79 * v - sag * (0.85 - 0.43 * v) + 0.08 * v * sin(11 * u + v)
    wave = 19 * u + 1.9 * sin(4 * u + v * 3) + v * 2
    y = (
        (0.06 + 0.18 * v) * sin(wave)
        + 0.27 * sag * sin(16 * v + 3 * sag + 1.5 * u)
        + 0.047 * cos(2 * wave)
    )
    color = np.zeros((*u.shape, 3)) + [0.014, 0.12, 0.16]
    edge = np.minimum(1 - abs(u), np.minimum(v, 1 - v))
    color[(edge < 0.019) | ((edge > 0.033) & (edge < 0.048))] = [0.76, 0.38, 0.073]
    patch("Silk", np.stack([x, y, z], 2), color, 0.32, 0.21, 0.009)
    save("Silk")


vane()
silk()
