"""Blender batch worker. Build once, render probes, update one atlas and pack."""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import bpy as b
import numpy as np
from mathutils import Matrix

d = Path(sys.argv[-1])
cfg = json.loads((d / "input.json").read_text(encoding="utf8"))
finished = "groom_file" in cfg
precision = cfg.get("precision", False)
silk = cfg.get("wardrobe") == "silk"
here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parents[1]), cfg["lab"]]
from operators.portrait_run import curves, native_rig  # noqa: E402
import fittings  # noqa: E402 - supplied by the selected portrait lab
import ocular  # noqa: E402

start = time.perf_counter()
stamps = {}


def mark(name):
    stamps[name] = time.perf_counter() - start
    print("AW", name, round(stamps[name], 2), flush=True)


b.ops.wm.read_factory_settings(use_empty=True)
scene = b.context.scene
scene.render.engine = "CYCLES"
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 6
scene.cycles.transparent_max_bounces = 12
scene.cycles_curves.shape = "THICK"
scene.cycles_curves.subdivisions = 1
scene.render.use_persistent_data = True
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.world = b.data.worlds.new("Studio")
scene.world.color = (0.135, 0.142, 0.16)
prefs = b.context.preferences.addons["cycles"].preferences
device = "CPU"
for backend in ("OPTIX", "CUDA", "HIP", "METAL"):
    try:
        prefs.compute_device_type = backend
        prefs.get_devices()
    except (TypeError, RuntimeError):
        continue
    for dev in prefs.devices:
        dev.use = dev.type == backend
    if any(dev.use for dev in prefs.devices):
        scene.cycles.device = "GPU"
        device = backend
        break
print("AW DEVICE", device, flush=True)


def mat(name, color, rough=0.5):
    m = b.data.materials.new(name)
    m.use_nodes = True
    bs = m.node_tree.nodes["Principled BSDF"]
    bs.inputs[0].default_value = (*color, 1.0)
    bs.inputs["Roughness"].default_value = rough
    return m


def co(v):
    return np.ascontiguousarray(v[:, [0, 2, 1]] * [0.01, -0.01, 0.01], dtype="f")


z = np.load(d / "mesh.npz")
v = z["vertices"]
f = z["faces"]
mesh = b.data.meshes.new("Fitted head")
mesh.from_pydata(co(v).tolist(), [], f.tolist())
mesh.update()
head = b.data.objects.new("Portrait", mesh)
b.context.collection.objects.link(head)
skin = mat("Skin", (0.55, 0.3, 0.2))
mesh.materials.append(skin)
mesh.materials.append(mat("Eyes", (0.4, 0.38, 0.33)))
mesh.polygons.foreach_set("material_index", (f.min(1) >= 3931).astype("i"))
mesh.polygons.foreach_set("use_smooth", [True] * len(f))
sub = head.modifiers.new("Smooth surface", "SUBSURF")
sub.levels = sub.render_levels = 2
head.shape_key_add(name="Basis")
initial = head.shape_key_add(name="Initial fit", from_mix=False)
initial.data.foreach_set("co", co(z["initial"]).ravel())
initial.value = 0.0
fittings.install(d, head, {}, mat, co, v)
ocular.install(d, head, mat, co, v)
eye = mesh.materials[1].node_tree
if cfg.get("iris") is not None:
    old = next(n for n in eye.nodes if n.type == "TEX_IMAGE")
    a = np.array(old.image.pixels[:], dtype="f").reshape(512, 512, 4)
    y, x = np.mgrid[-14.5:14.5:512j, -14.5:14.5:512j]
    r = np.hypot(x, y)
    t = np.clip((r - 2.55) / 0.52, 0, 1) * np.clip((5.85 - r) / 0.67, 0, 1)
    pigment = np.array(cfg["iris"])
    if finished or cfg.get("calibrated_sclera"):
        pigment = np.maximum(pigment, [0.046, 0.021, 0.010])
        a[:, :, :3] *= 1 - 0.32 * np.clip((r - 6.0) / 1.8, 0, 1)[:, :, None]
        if cfg.get("stage_feedback") or cfg.get("calibrated_sclera"):
            # Dampen the white annulus between the limbus and the scleral gradient.
            a[:, :, :3] *= (
                1
                - 0.49 * np.exp(-(((r - 6.31) / 0.78) ** 2))
                - 0.13 * np.clip((r - 6.2) / 1.2, 0, 1)
            )[:, :, None]
    a[:, :, :3] *= 1 + t[:, :, None] * (pigment / [0.152, 0.092, 0.05] - 1)
    a[:, :, :3] *= 1 - 0.38 * np.clip((r - 5.85) / 1.6, 0, 1)[:, :, None]
    if precision:
        import precision_look

        a[:, :, :3] = precision_look.iris(a[:, :, :3], pigment, x, y)
    image = b.data.images.new("Measured iris", width=512, height=512, float_buffer=True)
    image.pixels.foreach_set(a.ravel())
    image.pack()
    old.image = image
    next(n for n in eye.nodes if n.type == "GAMMA").inputs[1].default_value = 1.08
tree = skin.node_tree
bs = tree.nodes["Principled BSDF"]
tex = next(n for n in tree.nodes if n.type == "TEX_IMAGE")
bs.inputs["Subsurface Weight"].default_value = 0.095
bs.inputs["Subsurface Scale"].default_value = 0.012
bs.inputs["Specular IOR Level"].default_value = 0.31
noise = tree.nodes.new("ShaderNodeTexNoise")
noise.inputs["Scale"].default_value = 645
noise.inputs["Detail"].default_value = 3.5
bump = tree.nodes.new("ShaderNodeBump")
bump.inputs["Strength"].default_value = 0.27
bump.inputs["Distance"].default_value = 0.00125
tree.links.new(noise.outputs[0], bump.inputs["Height"])
relief = tree.nodes.new("ShaderNodeBump")
relief.inputs["Strength"].default_value = 0.21
relief.inputs["Distance"].default_value = 0.0026
tree.links.new(tex.outputs[0], relief.inputs["Height"])
tree.links.new(bump.outputs[0], relief.inputs["Normal"])
tree.links.new(relief.outputs[0], bs.inputs["Normal"])
if precision:
    import precision_look

    precision_look.install(d, head, tree, bs, tex)
b.context.view_layer.update()
if finished:
    from operators.portrait_run import portrait_groom
    import portrait_cloth

    counts = portrait_groom.install(d, head, cfg)
    if precision:
        import groom_field

        groom_field.apply(d, head)
    portrait_cloth.install(silk)
    if precision:
        precision_look.verify_displacement(head)
    mark("native_groom")
else:
    counts = curves.install(d, head, cfg["hair_color"])
rig = native_rig.install(d, head, co, v)
native_rig.check_rest(head, co(v))
native_rig.portrait_collection(rig)
b.data.texts.load(str(Path(cfg["lab"]) / "apply_guides.py"))
lights = [
    ((-2.6, -3.4, 3.3), 445, 3.8, (1.0, 0.94, 0.9)),
    ((3, -3, 1.2), 200, 3.2, (0.85, 0.91, 1.0)),
    ((1, 2.5, 3), 255, 2.3, (0.94, 0.96, 1.0)),
    ((-1.2, -3, 1.7), 15, 0.52, (1.0, 1.0, 1.0)),
]
if finished:
    scene.world.color = (0.13, 0.145, 0.17) if silk else (0.062, 0.055, 0.051)
    lights = [
        (
            (-3.2, -3.9, 3.1),
            540 if silk else 500,
            3.35 if silk else 2.7,
            (1.0, 0.9, 0.8),
        ),
        ((3.4, -2.9, 1.1), 210 if silk else 116, 4.0, (0.74, 0.85, 1.0)),
        (
            (2, 2.9, 2.4),
            490 if silk else 385,
            2.1,
            (0.64, 0.78, 1.0) if silk else (1.0, 0.64, 0.39),
        ),
        ((-2.3, 2.1, 1.6), 170, 1.7, (0.81, 0.89, 1.0)),
        ((-0.79, -3.1, 1.23), 19, 0.61, (1.0, 0.99, 0.97)),
    ]
    if precision:
        lights[2] = (
            lights[2][0],
            345 if silk else 295,
            2.65,
            (0.76, 0.85, 1.0) if silk else (1.0, 0.81, 0.67),
        )
        lights[-1] = (lights[-1][0], 22, 0.41, lights[-1][3])
    scene.cycles.adaptive_threshold = 0.009 if precision else 0.013
    scene.cycles.transparent_max_bounces = 24
    scene.cycles_curves.subdivisions = 2
for loc, power, size, color in lights:
    b.ops.object.light_add(type="AREA", location=loc)
    o = b.context.object
    o.data.energy = power
    o.data.shape = "DISK"
    o.data.size = size
    o.data.color = color
    o.visible_glossy = loc[1] > 0 or size < 1
    o.rotation_euler = (-o.location).to_track_quat("-Z", "Y").to_euler()


def make_camera(name, M, wh):
    lens = b.data.cameras.new(name)
    cam = b.data.objects.new(name, lens)
    b.context.collection.objects.link(cam)
    lens.type = "ORTHO"
    scale = np.linalg.norm(M[0, :3])
    lens.ortho_scale = 0.01 * max(wh) / scale
    orient = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    right, down = M[:, :3] @ orient / scale
    back = np.cross(right, -down)
    cam.rotation_euler = Matrix(np.array([right, -down, back]).T.tolist()).to_euler()
    cam.location = (
        8 * back + 0.01 * (np.array(wh) / 2 - M[:, 3]) @ np.array([right, down]) / scale
    )
    return cam


cams = []
for j, key in enumerate(["Front", "Oblique"]):
    meta = cfg["views"][j]
    wh = np.array([meta["width"], meta["height"]])
    cams.append((make_camera(key, z["cameras"][j], wh), wh))
wh = cams[0][1]
for angle, key in [(90, "Profile"), (-30, "Unseen")]:
    a = math.radians(angle)
    R = np.array([[math.cos(a), 0, -math.sin(a)], [0, -1, 0]])
    k = min(wh) / 298
    M = np.c_[k * R, wh * 0.5 + [k * (-44 * math.sin(a)), k * 6]]
    cams.append((make_camera(key, M, wh), wh))


def settings(j, size, samples):
    scene.camera, wh = cams[j]
    scene.render.resolution_x, scene.render.resolution_y = map(
        int, np.rint(wh * size / max(wh))
    )
    scene.cycles.samples = samples


def render(j, name, size, samples):
    settings(j, size, samples)
    scene.render.filepath = str(d / (name + ".png"))
    b.ops.render.render(write_still=True)
    mark(name)


mark("assembly")
for i in range(2):
    render(i, "probe" + str(i), 564, 10)
env = os.environ.copy()
for k in ["PYTHONHOME", "PYTHONPATH"]:
    env.pop(k, None)
subprocess.run([cfg["python"], str(here / "feedback.py"), str(d)], env=env, check=True)
original = tex.image
tex.image = b.data.images.load(str(d / "Pigment.png"))
tex.image.pack()
if original.users == 0:
    b.data.images.remove(original)
mark("material_feedback")
if finished:
    # Keep the measured axes. Centre the head within a larger bust framing
    # after the two registered probes have been used for material response.
    from mathutils import Vector

    wh = np.array([1200, 1440])
    for j, (cam, _) in enumerate(cams):
        cam.data.ortho_scale = 4.47 if silk else 4.10
        cam.location = Vector(
            (0, 0.36, -0.435 if silk else -0.34)
        ) + cam.rotation_euler.to_matrix() @ Vector((0, 0, 8.0))
        cams[j] = (cam, wh)
    world = scene.world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    link = world.node_tree.links.new
    nodes.clear()
    output = nodes.new("ShaderNodeOutputWorld")
    mix = nodes.new("ShaderNodeMixShader")
    link(nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"], mix.inputs[0])
    fill = nodes.new("ShaderNodeBackground")
    fill.inputs[0].default_value = (*world.color, 1.0)
    link(fill.outputs[0], mix.inputs[1])
    bg = nodes.new("ShaderNodeBackground")
    coord = nodes.new("ShaderNodeTexCoord")
    distance = nodes.new("ShaderNodeVectorMath")
    distance.operation = "DISTANCE"
    distance.inputs[1].default_value = (0.35, 0.54, 0)
    link(coord.outputs["Window"], distance.inputs[0])
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (
        (0.365, 0.425, 0.52, 1) if silk else (0.16, 0.121, 0.096, 1)
    )
    ramp.color_ramp.elements[1].color = (
        (0.07, 0.093, 0.135, 1) if silk else (0.018, 0.014, 0.016, 1)
    )
    ramp.color_ramp.elements[1].position = 0.72
    link(distance.outputs[1], ramp.inputs[0])
    link(ramp.outputs[0], bg.inputs[0])
    link(bg.outputs[0], mix.inputs[2])
    link(mix.outputs[0], output.inputs[0])
    rig.hide_set(True)
    rig.show_in_front = False
    b.context.view_layer.update()
    native_rig.check_rest(head, co(v))
if finished and cfg.get("stage_feedback"):
    hidden = [ob for ob in scene.objects if ob.type == "CURVES" and not ob.hide_render]
    for ob in hidden:
        ob.hide_render = True
    if precision:
        scene.render.image_settings.color_depth = "16"

    def stages(name):
        render(0, name, 1440 if precision else 960, 32 if precision else 24)
        if precision:
            render(1, name + "Oblique", 1440, 32)

    stages("Skin")
    clay = mat("Surface check", (0.42, 0.40, 0.38), 0.52)
    mesh.materials[0] = clay
    stages("Clay")
    mesh.materials[0] = skin
    for ob in hidden:
        ob.hide_render = False
size, samples = (1440, 64) if finished else (1080, 36)
settings(0, size, samples)
scene.render.filepath = "//Front.png"
scene.render.image_settings.color_depth = "16"
b.ops.object.select_all(action="DESELECT")
head.select_set(True)
b.context.view_layer.objects.active = head
b.ops.file.pack_all()
b.ops.wm.save_as_mainfile(filepath=str(d / "Portrait.blend"), compress=True)
mark("packed")
for j, (cam, wh) in enumerate(cams):
    if finished and j == 3:
        break
    render(j, cam.name, size, samples)
(d / "worker.json").write_text(
    json.dumps(dict(curves=counts, seconds=stamps, device=device), indent=2)
)
if finished and cfg.get("stage_feedback"):
    subprocess.run(
        [cfg["python"], str(here / "render_constraints.py"), str(d)],
        env=env,
        check=True,
    )
