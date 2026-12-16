import bpy as b, bmesh, sys, numpy as np
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.portrait_relief import fibers, groove
from operators.finish import finish

out = Path("../../experiments/ember").resolve()
s = b.context.scene
s.frame_set(90)
o = s.objects["Body"]
h = np.array(s.objects["Skeleton"].data.bones["head"].head_local)
o.modifiers["Costume skin"].show_viewport = False
o.modifiers["Smooth"].levels = 2
b.context.view_layer.update()
me = b.data.meshes.new_from_object(o.evaluated_get(b.context.evaluated_depsgraph_get()))
bm = bmesh.new()
bm.from_mesh(me)
bmesh.ops.delete(
    bm, geom=[v for v in bm.verts if v.co.z < h[2] - 0.122], context="VERTS"
)
bm.to_mesh(me)
bm.free()
for ob in list(s.objects):
    if ob.name == "Eyes":
        ob.parent = None
        ob.location = (0, 0, 0)
        ob.data.shape_keys.animation_data_clear()
        ob.data.shape_keys.key_blocks[1].value = 0
    else:
        s.collection.objects.unlink(ob)
face = b.data.objects.new("Ember | head", me)
s.collection.objects.link(face)
p = (np.array([v.co for v in me.vertices]) - h) * 1000
x, y, z = p.T.copy()
a = abs(x)
S = np.sign(x)


def g(X, Z, W, H):
    return np.exp(-(((a - X) / W) ** 2) - ((z - Z) / H) ** 2)


def c(v):
    return np.clip(v, 0, 1)


front = c((-y - 18) / 45)
q = p.copy()
q[:, 0] += (
    S
    * c((5 - y) / 40)
    * (
        5.8 * g(52, -26, 17, 32)
        + 2.6 * g(53, 18, 16, 15)
        + 3 * g(18, -55, 15, 15)
        + 2 * g(21, -27, 10, 10)
        + 1.35 * g(14, 0, 5, 8)
        - 1.8 * g(25, -100, 18, 25)
    )
)
q[:, 2] += front * (
    -2.1 * g(14, 55, 12, 6)
    - 2.5 * g(22, -27, 8, 7)
    - 1.3 * g(7, -56, 20, 16)
    + 0.85 * g(37, 40, 11, 3)
)
D = 7.6 * g(20, 51 + 0.2 * a, 24, 8) + 3 * g(7, 57, 11, 15) + 2.2 * g(43, 62, 14, 9)
D += (
    10.6 * g(4, 6, 11, 15)
    + 5.1 * g(3, 22, 8, 17)
    + 3.5 * g(14, 0, 5, 6)
    - 1.5 * g(11, -4, 3, 2)
)
D += 5.5 * g(46, 21, 21, 14) - 2.8 * g(41, -9, 13, 16) + 2.6 * g(28, 32, 14, 4)
D += (
    4.2 * g(9, -26, 23, 16)
    + 11 * g(6, -55, 24, 15)
    + 3 * g(25, -50, 19, 14)
    - 2 * g(8, -43, 14, 3)
)
D += 1.3 * g(4, -16, 2, 6) - 0.6 * g(0, -16, 2, 5)
D -= 1.35 * groove(a, 3.6 + 0.22 * (z - 57), 1.35) * g(6, 61, 9, 9)
D -= 1.65 * groove(a, 18 - 0.39 * z - 0.004 * z * z, 1.65) * g(23, -14, 13, 16)
D -= 0.82 * groove(z, 29 + 0.014 * (a - 29) ** 2, 0.95) * g(32, 30, 14, 6)
for j in range(3):
    D -= (
        0.4
        * groove(z, 71 + j * 5 + 0.0019 * a * a + 0.55 * np.sin(x / 5 + j), 0.88)
        * g(13, 76, 25, 11)
    )
    D -= 0.43 * groove(z, 43 + (a - 44) * (0.17 - j * 0.31), 0.8) * g(49, 43, 7, 6)
D += 0.7 * np.sin(x * 0.09) * g(28, 12, 22, 22)
q[:, 1] -= front * D
q[:, 2] -= front * 1.1 * g(32, 48, 11, 2.7)
me.vertices.foreach_set("co", (p * 0.001).astype("f").ravel())
face.shape_key_add(name="Rest")
key = face.shape_key_add(name="Ember sculpt")
key.data.foreach_set("co", (q * 0.001).astype("f").ravel())
key.value = 1
me.update()
face.modifiers.new("Polish", "SUBSURF").render_levels = 1
print("vertices", len(p), flush=True)
tree = BVHTree.FromPolygons(q, [tuple(f.vertices) for f in me.polygons])


def mat(name, color, rough):
    m = b.data.materials.new(name)
    m.use_nodes = True
    bs = m.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = (*color, 1)
    bs.inputs["Roughness"].default_value = rough
    return m


skin = mat("Weathered skin", (0.35, 0.15, 0.09), 0.47)
me.materials.clear()
me.materials.append(skin)
im = b.data.images.load(str(out / "ref.png"))
w, ht = im.size
pix = np.empty(w * ht * 4, "f")
im.pixels.foreach_get(pix)
gray = pix.reshape(ht, w, 4)[::-1, :, :3].mean(2)
U = np.clip((383 + q[:, 0] * 2.45).astype(int), 50, 690)
V = np.clip((294 + (44 - q[:, 2]) * 2.52).astype(int), 40, 680)
detail = np.log(gray + 0.025)
low = np.mean(
    [detail[V + j, U + i] for i in range(-10, 11, 3) for j in range(-10, 11, 3)], axis=0
)
d = (
    np.clip(detail[V, U] - low, -0.48, 0.48)
    * front
    * c((65 - a) / 17)
    * c((111 - z) / 18)
    * c((z + 70) / 20)
)
col = np.tile([0.356, 0.158, 0.089, 1.0], (len(p), 1))
col[:, :3] *= (
    1
    + 0.46 * d
    - 0.27 * g(30, 43, 18, 10)
    - 0.18 * g(16, -50, 36, 21)
    - 0.16 * g(36, 54, 18, 6)
)[:, None]
col[:, :3] += front[:, None] * (
    g(9, -28, 15, 6)[:, None] * [-0.097, -0.095, -0.038]
    + g(43, 15, 18, 12)[:, None] * [0.024, -0.011, -0.005]
)
att = me.color_attributes.new(name="Complexion", type="FLOAT_COLOR", domain="POINT")
att.data.foreach_set("color", col.astype("f").ravel())
nt = skin.node_tree
L = nt.links.new


def N(t):
    return nt.nodes.new("ShaderNode" + t)


bs = nt.nodes.get("Principled BSDF")
bs.inputs["Subsurface Weight"].default_value = 0.105
bs.inputs["Subsurface Scale"].default_value = 0.002
attr = N("VertexColor")
attr.layer_name = "Complexion"
coord = N("TexCoord")
prev = None
for scale, depth in [(155, 0.00014), (1360, 0.00009)]:
    noise = N("TexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 2.8
    L(coord.outputs["Object"], noise.inputs[0])
    bump = N("Bump")
    bump.inputs["Distance"].default_value = depth
    bump.inputs["Strength"].default_value = 0.52
    L(noise.outputs[0], bump.inputs["Height"])
    if prev:
        L(prev.outputs[0], bump.inputs["Normal"])
    prev = bump
    if scale == 155:
        mix = N("MixRGB")
        mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 0.32
        L(attr.outputs[0], mix.inputs[1])
        L(noise.outputs[0], mix.inputs[2])
        L(mix.outputs[0], bs.inputs["Base Color"])
L(prev.outputs[0], bs.inputs["Normal"])
L(noise.outputs[0], bs.inputs["Roughness"])
rng = np.random.default_rng(47)
r = rng.random
norm = rng.normal
black = mat("Ink", (0.014, 0.007, 0.004), 0.49)
umber = mat("Walnut", (0.046, 0.021, 0.011), 0.52)
salt = mat("Ash", (0.19, 0.154, 0.12), 0.52)


def groom(name, paths, width, grey):
    paths = np.array(paths)
    t = np.linspace(0, 1, paths.shape[1])
    ids = r(len(paths))
    for m, idx in [
        (salt, ids < grey),
        (umber, (ids >= grey) & (ids < 0.24)),
        (black, ids >= 0.24),
    ]:
        if idx.any():
            fibers(name, paths[idx], width * (1 - 0.97 * t**2), m)


def hairline(arr, u, v, dx, dz, lift):
    root, n, _, _ = tree.ray_cast(Vector((u, -170, v)), Vector((0, 1, 0)), 145)
    if root is None or n.y > -0.19:
        return
    delta = Vector((dx, 0, dz))
    delta -= n * delta.dot(n)
    root = np.asarray(root)
    t = np.linspace(0, 1, 6)[:, None]
    arr.append(
        root
        + t * np.asarray(delta)
        + np.asarray(n) * (lift * t * (1.8 - 0.8 * t) - 0.12)
        + np.sin(np.pi * t) * norm(0, 0.35, 3)
    )


brows = []
beard = []
moustache = []
for sign in [-1, 1]:
    for _ in range(2700):
        t = r()
        u = 10 + 43 * t
        v = 50.7 + 8 * np.sin(2 * t) + norm(0, 1.6 - 0.72 * t)
        hairline(
            brows,
            u * sign,
            v,
            sign * (3 + 4 * t + r()),
            4.2 - 6 * t + norm(0, 0.9),
            0.8 + r(),
        )
    for _ in range(5400):
        t = r()
        u = 1 + 30 * t
        v = -12 - 3 * t - 9 * t**3 + norm(0, 1.65)
        hairline(
            moustache,
            u * sign,
            v,
            sign * (2 + 5 * np.sin(t * 3) + norm()),
            -5 - r() * 4 - 4 * t**3,
            0.7 + 2 * r(),
        )
    for _ in range(43500):
        u = r() * 69
        v = -72 + 86 * r()
        border = -44 + 0.008 * u * u + 0.00008 * u**3
        prob = c((border - v + norm(0, 3)) / 11) * c((v + 73 - 0.0065 * u * u) / 6)
        if u < 11 and -49 < v < -37:
            prob = max(prob, 0.54 * (1 - u / 13))
        if r() > prob:
            continue
        length = 3 + r() * 5 + 4 * np.exp(-((u / 24) ** 2))
        hairline(
            beard, sign * u, v, sign * (norm(0, 1.6) - u * 0.05), -length, 1 + r() * 3
        )
groom("Brow", brows, 0.061, 0.016)
groom("Moustache", moustache, 0.054, 0.086)
groom("Beard", beard, 0.061, 0.135)


# Layered locks, cubic interpolation of guide points from part to nape
def guide(points):
    p = np.array([points[0], *points, points[-1]])
    a, b1, c1, d = [p[i : i + len(points) - 1] for i in range(4)]
    t = np.linspace(0, 1, 5, endpoint=False)[None, :, None]
    return (
        0.5
        * (
            2 * b1[:, None]
            + (-a + c1)[:, None] * t
            + (2 * a - 5 * b1 + 4 * c1 - d)[:, None] * t * t
            + (-a + 3 * b1 - 3 * c1 + d)[:, None] * t**3
        )
    ).reshape(-1, 3)


for side in (-1, 1):
    paths = []
    for i in range(105):
        t = (i + r()) / 105
        sn = np.sin(t * 2.26)
        co = np.cos(t * 2.26)
        u = side
        k = norm(0, 5)
        L = norm(-92, 19) + 38 * co
        pts = [
            (u * norm(0, 3), -83 + 170 * t, 106 + 36 * sn),
            (u * 27, -92 + 174 * t, 128 + 26 * sn),
            (u * 54, -88 + 161 * t, 119 + 20 * sn),
            (u * (62 + 25 * sn + k), -86 + 181 * t, 86 + 13 * sn),
            (u * (59 + 32 * sn + k), -85 + 183 * t, 40),
            (u * (61 + 35 * sn + k + norm(0, 8)), -76 + 182 * t, 3),
            (u * (73 + 24 * sn + k + norm(0, 8)), -65 + 177 * t, L * 0.58),
            (u * (80 + 8 * sn + norm(0, 10)), -51 + 177 * t, L),
        ]
        line = guide(pts)
        tt = np.linspace(0, 1, len(line))[:, None]
        for j in range(132):
            paths.append(
                line
                + norm(0, [3.6, 4.2, 2.4], 3) * (1 - 0.62 * tt)
                + np.sin(tt * 9 + r() * 6) * norm(0, 1.2, 3)
                + tt**3 * norm(0, 5, 3)
            )
    groom("Loose locks", paths, 0.088, 0.018)
# Cinematic neutral studio
s.world.color = (0.085, 0.101, 0.13)


def aim(ob, at):
    ob.rotation_euler = (Vector(at) - ob.location).to_track_quat("-Z", "Y").to_euler()


for loc, power, size, color in [
    ((-0.54, -0.72, 0.42), 13, 0.52, (1, 0.78, 0.62)),
    ((0.54, -0.5, 0.21), 5, 0.55, (0.65, 0.81, 1)),
    ((0.38, 0.45, 0.52), 28, 0.38, (0.82, 0.87, 1)),
    ((-0.58, 0.17, 0.07), 12, 0.28, (1, 0.53, 0.24)),
    ((0.03, -0.48, 0.1), 0.36, 0.1, (1, 0.88, 0.76)),
]:
    b.ops.object.light_add(type="AREA", location=loc)
    ob = b.context.object
    ob.data.energy = power
    ob.data.size = size
    ob.data.color = color
    aim(ob, (0, -0.05, 0.03))
cam = b.data.objects.new("Study", b.data.cameras.new("Portrait"))
s.collection.objects.link(cam)
s.camera = cam
cam.data.type = "ORTHO"
cam.data.ortho_scale = 0.315
s.render.resolution_x = 960
s.render.resolution_y = 1120
s.render.resolution_percentage = 100
s.cycles.samples = 22
s.cycles.device = "GPU"
prefs = b.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "OPTIX"
s.render.use_persistent_data = True
s.render.film_transparent = False


def view(angle):
    rad = np.radians(angle)
    cam.location = (np.sin(rad), -0.012 - np.cos(rad), 0.034)
    aim(cam, (0, -0.012, 0.034))


def render(name):
    s.render.filepath = str(out / (name + ".png"))
    b.ops.render.render(write_still=True)


for angle in [34, 0, 90]:
    view(angle)
    if angle == 34:
        b.ops.file.pack_all()
        b.ops.wm.save_as_mainfile(filepath=str(out / "Ember.blend"), compress=True)
    render(str(angle))
for ob in s.objects:
    if ob.type == "CURVES":
        ob.hide_render = True
s.view_layers[0].material_override = mat("Clay", (0.32, 0.31, 0.3), 0.6)
s.cycles.samples = 10
for angle in (0, 34, 90):
    view(angle)
    render("clay" + str(angle))
