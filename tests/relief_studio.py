import bpy as b
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.finish import finish

out = Path(__file__).resolve().parents[3] / "experiments/surface-diagnostics"
d = np.load(out / "relief.npz")
b.ops.wm.read_factory_settings(use_empty=True)
s = b.context.scene
s.world = b.data.worlds.new("Studio")
s.world.color = (0.11, 0.135, 0.17)
gold = finish(
    "Antique brass",
    [(0.15, (0.085, 0.038, 0.014)), (0.78, (0.69, 0.35, 0.108))],
    (0.32, 0.44),
    4,
    190,
    0.00025,
    metal=0.79,
)
for key, offset in [("flat", -2.09), ("smooth", 0.12), ("bent", 2.16)]:
    mesh = b.data.meshes.new(key)
    mesh.from_pydata(d[key].tolist(), [], d["triangles"].tolist())
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    obj = b.data.objects.new(key, mesh)
    s.collection.objects.link(obj)
    obj.location = (offset, 0, 0)
    obj.rotation_euler = (0.15, -0.34, -0.065)
    mesh.materials.append(gold)
    obj.modifiers.new("Backing", "SOLIDIFY").thickness = 0.065
    bevel = obj.modifiers.new("Rim", "BEVEL")
    bevel.width = 0.006
    bevel.segments = 3
    bevel.angle_limit = 1.25
b.ops.mesh.primitive_plane_add(size=25, location=(0, 0, -1.15))
b.context.object.data.materials.append(
    finish(
        "Slate",
        [(0, (0.008, 0.011, 0.016)), (1, (0.038, 0.052, 0.065))],
        (0.74, 0.85),
        1,
        120,
        0.0007,
    )
)
for loc, power, size, col in [
    ((-4, 3, 2.1), 430, 3, (1, 0.74, 0.49)),
    ((3, 3, 4), 550, 3.8, (0.95, 0.96, 1)),
    ((0, -4, 1), 240, 2.4, (1, 0.68, 0.37)),
]:
    b.ops.object.light_add(type="AREA", location=loc)
    light = b.context.object
    light.rotation_euler = (-light.location).to_track_quat("-Z", "Y").to_euler()
    light.data.energy = power
    light.data.size = size
    light.data.color = col
b.ops.object.camera_add(location=(0, 0, 8))
s.camera = b.context.object
s.camera.data.type = "ORTHO"
s.camera.data.ortho_scale = 6.65
s.render.engine = "CYCLES"
s.cycles.samples = 12
s.cycles.use_denoising = True
prefs = b.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "OPTIX"
s.cycles.device = "GPU"
s.render.resolution_x = 1800
s.render.resolution_y = 720
s.render.resolution_percentage = 100
s.render.filepath = str(out / "relief.png")
b.ops.wm.save_as_mainfile(filepath=str(out / "Relief.blend"), compress=True)
b.ops.render.render(write_still=True)
