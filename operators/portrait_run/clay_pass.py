"""Blender worker: orthographic clay and numerical displacement passes."""

import sys
from pathlib import Path

import bpy as b
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

d = Path(sys.argv[-1])
z = np.load(d / "geometry.npz")
b.ops.wm.read_factory_settings(use_empty=True)
s = b.context.scene
s.render.engine = "CYCLES"
s.cycles.samples = 16
s.cycles.max_bounces = 3
s.cycles.use_denoising = True
s.render.use_persistent_data = True
s.render.resolution_percentage = 100
s.render.image_settings.file_format = "PNG"
s.render.image_settings.color_mode = "RGBA"
s.render.image_settings.color_depth = "16"
s.render.film_transparent = True
s.world = b.data.worlds.new("Fill")
s.world.color = (0.3,) * 3
prefs = b.context.preferences.addons["cycles"].preferences
for backend in ("OPTIX", "CUDA", "METAL", "HIP"):
    try:
        prefs.compute_device_type = backend
        prefs.get_devices()
    except (TypeError, RuntimeError):
        continue
    for dev in prefs.devices:
        dev.use = dev.type == backend
    if any(dev.use for dev in prefs.devices):
        s.cycles.device = "GPU"
        break


def link(name, data):
    obj = b.data.objects.new(name, data)
    s.collection.objects.link(obj)
    return obj


cam = s.camera = link("Orthographic", b.data.cameras.new("Fixed"))
cam.data.type = "ORTHO"
cam.location.z = 8
for name, pos, power, size in [
    ("Key", (-3, 4, 4), 495, 3.3),
    ("Fill", (4, 1, 3), 160, 4),
    ("Rim", (2, 3, -3), 350, 3),
]:
    light = link(name, b.data.lights.new(name, "AREA"))
    light.location = pos
    light.rotation_euler = Vector([-x for x in pos]).to_track_quat("-Z", "Y").to_euler()
    light.data.energy = power
    light.data.shape = "DISK"
    light.data.size = size

clay = b.data.materials.new("Clay")
clay.use_nodes = True
bs = clay.node_tree.nodes["Principled BSDF"]
bs.inputs["Base Color"].default_value = (0.46, 0.46, 0.46, 1)
bs.inputs["Roughness"].default_value = 0.82
value = b.data.materials.new("Displacement magnitude")
value.use_nodes = True
nodes = value.node_tree.nodes
attr = nodes.new("ShaderNodeAttribute")
attr.attribute_name = "magnitude"
em = nodes.new("ShaderNodeEmission")
value.node_tree.links.new(attr.outputs["Fac"], em.inputs["Color"])
value.node_tree.links.new(em.outputs[0], nodes["Material Output"].inputs[0])


def render(name):
    s.render.filepath = str(d / (name + ".png"))
    b.ops.render.render(write_still=True)


for row, (M, (w, h)) in enumerate(zip(z["cameras"], z["sizes"])):
    scale = np.linalg.norm(M[0, :3])
    right, up = M[:, :3] * [[1], [-1]] / scale
    rot = np.stack([right, up, np.cross(right, up)])
    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-6)
    s.render.resolution_x = int(w)
    s.render.resolution_y = int(h)
    cam.data.ortho_scale = float(max(w, h) * 0.01 / scale)
    cam.location.xy = (
        (w / 2 - M[0, 3]) * 0.01 / scale,
        (M[1, 3] - h / 2) * 0.01 / scale,
    )
    b.context.view_layer.update()
    for col, v in enumerate(z["stages"]):
        coords = v @ rot.T * 0.01
        # Guard against changes in Blender camera fit, handedness or origin.
        for i in range(0, len(v), 101):
            u, r, _ = world_to_camera_view(s, cam, Vector(coords[i]))
            assert (
                np.linalg.norm(
                    np.array([u * w, (1 - r) * h]) - (M[:, :3] @ v[i] + M[:, 3])
                )
                < 0.01
            )
        mesh = b.data.meshes.new("Surface")
        mesh.from_pydata(coords.tolist(), [], z["faces"].tolist())
        mesh.update()
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        obj = link("Head", mesh)
        mesh.materials.append(clay)
        mod = obj.modifiers.new("Same subdivision as production", "SUBSURF")
        mod.levels = mod.render_levels = 2
        s.view_settings.view_transform = "AgX"
        s.cycles.samples = 16
        s.cycles.use_denoising = True
        render(f"clay-{row}-{col}")
        if col == 2 and row in (0, 1):
            mesh.materials[0] = value
            scalar = mesh.attributes.new("magnitude", "FLOAT", "POINT")
            s.view_settings.view_transform = "Raw"
            s.cycles.samples = 3
            s.cycles.use_denoising = False
            for i, mm in enumerate(z["distances"]):
                scalar.data.foreach_set(
                    "value", np.ascontiguousarray(mm / float(z["limit"]), dtype="f")
                )
                mesh.update()
                render(f"field-{row}-{i}")
        b.data.objects.remove(obj, do_unlink=True)
        b.data.meshes.remove(mesh)
print("CALIBRATED CLAY PASSES OK")
