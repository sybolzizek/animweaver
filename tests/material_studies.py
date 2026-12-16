"""Blender background study. Supply a new output directory after --."""

import sys
from pathlib import Path
import bpy as b
from mathutils import Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.distribution import branch, clump, perturb, multiscale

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


def ribbons(name, p, w, col, metal=0):
    n, k, _ = p.shape
    v = np.stack([p - w, p + w], 2).reshape(-1, 3)
    a = np.arange(n * k).reshape(n, k)[:, :-1].ravel() * 2
    faces = a[:, None] + [0, 1, 3, 2]
    mesh = b.data.meshes.new(name)
    mesh.vertices.add(len(v))
    mesh.vertices.foreach_set("co", v.astype("f").ravel())
    mesh.loops.add(faces.size)
    mesh.polygons.add(len(a))
    mesh.polygons.foreach_set("loop_start", np.arange(len(a), dtype="i") * 4)
    mesh.loops.foreach_set("vertex_index", faces.astype("i").ravel())
    mesh.update()
    rgba = np.ones((n, k, 2, 4), "f")
    rgba[..., :3] = col[:, :, None, :]
    mesh.color_attributes.new(
        name="Pigment", type="FLOAT_COLOR", domain="POINT"
    ).data.foreach_set("color", rgba.ravel())
    obj(name, mesh, material(name, None, 0.39, metal))


def feather():
    setup((0, -0.7, 8), (0, 0, 0), 5.7, (0.035, 0.05, 0.075))
    b.ops.mesh.primitive_plane_add(size=20, location=(0, 0, -0.21))
    b.context.object.data.materials.append(material("Slate", (0.012, 0.024, 0.034)))

    def shaft(u):
        return np.stack(
            [
                4.36 * (u - 0.5),
                2.22 * (u - 0.5) - 0.22 * sin(pi * u),
                0.11 + 0.2 * sin(pi * u),
            ],
            -1,
        )

    u = np.linspace(0, 1, 120)
    strands("Rachis", shaft(u)[None], 0.036 * (1 - u**1.6) + 0.002, (0.67, 0.44, 0.24))
    for side in [-1, 1]:
        a = np.linspace(0.115, 0.998, 510)[:, None]
        t = np.linspace(0, 1, 48)
        wid = (0.73 + 0.12 * side) * sin(pi * (a - 0.11) / 0.89) ** 0.68
        wid *= 1 + 0.035 * sin(63 * a) + rng.normal(0, 0.016, a.shape)
        for split in [0.28, 0.54, 0.56, 0.77, 0.88]:
            wid *= 1 - 0.16 * np.exp(-(((a - split) / 0.004) ** 2))
        d = t * wid
        p = shaft(a + 0.245 * d * (0.64 + 0.36 * t))
        p += side * d[..., None] * [-0.45, 0.89, 0.08]
        p[..., 2] += 0.09 * sin(pi * t) * wid
        p = perturb(p, (0.003, 0.009), [1, 2], 31 + side, t)
        ids = np.arange(len(a)) // 10
        p = clump(p, p[5::10], ids, 0.44 * t**3)
        stripe = a + 0.105 * t + 0.022 * sin(6 * t) + 0.005 * sin(31 * a)
        color = np.where(
            (sin(48 * stripe) > 0.44)[..., None],
            [0.004, 0.019, 0.052],
            [0.008, 0.22, 0.64],
        )
        color = np.where((stripe > 0.87)[..., None], [0.024, 0.056, 0.12], color)
        color = np.where((stripe > 0.96)[..., None], [0.79, 0.84, 0.77], color)
        color = np.where((a < 0.235)[..., None], [0.15, 0.23, 0.31], color)
        color *= (
            rng.uniform(0.68, 1.35, a.shape)[..., None]
            * (1 + 0.34 * cos(5 * t))[None, :, None]
        )
        w = 0.0048 * (1 - 0.95 * t**8)[None, :, None] * np.array([0.86, 0.49, 0.04])
        ribbons("Vane", p, w, color, 0.32)
        down = branch(p[:65], 7, 0.009, 4, 0.3, 0.75, envelope=0.3 + 3 * t)[0]
        strands("Down", down, 0.0017 * (1 - 0.98 * t), (0.42, 0.45, 0.48))
    save("Feather")


def meadow():
    setup((0, -6, 2.45), (0, 0, 0.47), 4.35, (0.09, 0.13, 0.17))
    s.camera.data.dof.use_dof = True
    s.camera.data.dof.focus_distance = 6.3
    s.camera.data.dof.aperture_fstop = 0.33
    y, x = np.mgrid[-6:9:81j, -4:4:65j]
    z = (
        0.17 * sin(1.75 * x + 0.83 * y)
        + 0.13 * cos(2 * y - 0.6 * x)
        + 0.04 * sin(4 * x + y)
    )
    v = np.stack([x, y, z], 2).reshape(-1, 3)
    j = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    faces = np.vstack([j[:, None] + [0, 1, 66], j[:, None] + [0, 66, 65]])
    ground = b.data.meshes.new("Hill")
    ground.from_pydata(v.tolist(), [], faces.tolist())
    obj("Hill", ground, material("Soil", (0.042, 0.026, 0.012)))
    centers = v[faces].mean(1)
    density = np.exp(-0.08 * centers[:, 0] ** 2 - 0.044 * centers[:, 1] ** 2)
    layers = multiscale(
        v,
        faces,
        [
            (12000, density),
            (820, density * (0.55 + 0.45 * sin(3 * centers[:, 0] + centers[:, 1]))),
        ],
        23,
    )
    for level, (roots, _, _) in enumerate(layers):
        n = len(roots)
        t = np.linspace(0, 1, 11)
        x, y, z = roots.T
        gust = 0.47 + 0.27 * sin(2 * x + y) + 0.08 * sin(4 * y)
        h = (0.44 + 0.11 * cos(3 * x - y) + 0.39 * level) * rng.uniform(0.7, 1.25, n)
        p = (
            roots[:, None, :]
            + np.stack(
                [
                    gust[:, None] * t**2,
                    0.14 * sin(y[:, None] + t) * t,
                    t * (1 - 0.35 * gust[:, None] * t),
                ],
                2,
            )
            * h[:, None, None]
        )
        if level:
            strands("Stems", p, 0.003, (0.27, 0.32, 0.043))
            q = (
                p[:, -1, None, :]
                + np.stack(
                    [
                        gust[:, None] * t,
                        0.12 * t + 0 * x[:, None],
                        t * (1 - 0.32 * gust[:, None]),
                    ],
                    2,
                )
                * 0.24
            )
            ears, _ = branch(q, 10, 0.012, 11, 0.26, 0.35, 1.2, 0.45 + sin(pi * t))
            strands("Awns", ears, 0.0039 * (1 - 0.98 * t**3), (0.94, 0.63, 0.19))
            continue
        ids = np.repeat(np.arange(n), 7)
        a = rng.uniform(0, 2 * pi, (len(ids), 1))
        spread = rng.uniform(0.04, 0.27, (len(ids), 1))
        offset = np.stack([cos(a), sin(a), -0.78 + 0 * a], 2)
        blades = p[ids] + offset * (spread * (0.13 + t**1.8))[..., None]
        blades = clump(blades, p, ids, 0.45 * sin(pi * t))
        w = (0.005 + 0.009 * rng.random((len(ids), 1))) * (1 - t**2)
        w = w[..., None] * np.stack([cos(a + t), sin(a + t), 0.14 * sin(a - t)], 2)
        palette = rng.uniform(0.45, 1.45, (len(ids), 1, 1)) * np.array(
            [0.16, 0.345, 0.034]
        )
        col = palette * (0.12 + t[None, :, None] ** 1.6) + [0.004, 0.013, 0.001]
        col[:, :, 0] += 0.14 * t**4
        ribbons("Blades", blades, w, col)
    save("Meadow")


def yarn():
    setup((0, -1, 7), (0, 0, 0), 3.75, (0.03, 0.019, 0.018))
    t = np.linspace(0, 1, 181)
    center = np.stack(
        [
            5.4 * (t - 0.5),
            2 * (t - 0.5) + 0.21 * sin(2 * pi * t),
            0.09 * cos(2 * pi * t),
        ],
        1,
    )
    from operators.freeform import frame

    u, v = frame(center, twist=5 * pi * t)
    for i, col in enumerate(
        [(0.58, 0.078, 0.021), (0.91, 0.57, 0.25), (0.014, 0.24, 0.26)]
    ):
        a = i * 2 * pi / 3
        g = center + 0.285 * (u * cos(a) + v * sin(a))
        sub, ids = branch(g[None], 54, 0.265, 11 + i, twist=-10 * pi, wave=0.17)
        sub = perturb(sub, (0.012, 0.022), [3, 8, 12], 41 + i, np.minimum(1, t * 18))
        p, index = branch(sub, 38, 0.055, 81 + i, twist=18 * pi, wave=0.52)
        p = clump(p, sub, index, 0.22 + 0.14 * sin(12 * pi * t))
        strands("Ply " + str(i), p, rng.uniform(0.004, 0.007, (len(p), 1)), col)
        fuzz = perturb(sub, (0.082, 0.074), [6, 12, 17], 90 + i, np.minimum(1, t * 18))
        strands("Halo " + str(i), fuzz, 0.0019, col)
    save("Yarn")


feather()
meadow()
yarn()
