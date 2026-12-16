"""Blender background regression for native detail snapshots and mesh attachments."""

from pathlib import Path
import sys
import tempfile

if __name__ != "__main__":
    import unittest

    raise unittest.SkipTest("Run in Blender background mode")
import bpy

if not bpy.app.background:
    raise RuntimeError("Use a fresh Blender background session")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators/surface_edit"))
from blender_multires_detail import MultiresDetailLayer
from blender_surface_transfer import transfer_details

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add()
obj = bpy.context.object
name = obj.name
m = obj.modifiers.new("Sculpt", "MULTIRES")
for _ in range(2):
    bpy.ops.object.multires_subdivide(modifier=m.name)
m.levels = 2
bpy.context.view_layer.update()


def evaluated():
    return obj.evaluated_get(bpy.context.evaluated_depsgraph_get())


mesh = bpy.data.meshes.new_from_object(evaluated())
stamp = bpy.data.objects.new("Relief", mesh)
bpy.context.scene.collection.objects.link(stamp)
for v in stamp.data.vertices:
    v.co.z += 0.15 * np.exp(-5 * (v.co.x**2 + v.co.y**2))
stamp.select_set(True)
bpy.context.view_layer.objects.active = obj
bpy.context.view_layer.update()
assert bpy.ops.object.multires_reshape(modifier=m.name) == {"FINISHED"}
bpy.data.objects.remove(stamp, do_unlink=True)


def coords():
    bpy.context.view_layer.update()
    return np.array([v.co for v in evaluated().data.vertices])


sculpt = coords()
native = MultiresDetailLayer(obj)
native.update(0.0)
smooth = coords()
assert np.max(abs(sculpt - smooth)) > 0.05
native.update(0.5)
np.testing.assert_allclose(coords(), (smooth + sculpt) * 0.5, atol=2e-6)
m.levels = 1
m.render_levels = 2
layer = MultiresDetailLayer(obj)
report = layer.update(0.6)
assert (
    report["domains"]["viewport"]["vertices"] != report["domains"]["render"]["vertices"]
)
with tempfile.TemporaryDirectory() as tmp:
    file = str(Path(tmp) / "native.blend")
    bpy.ops.wm.save_as_mainfile(filepath=file)
    bpy.ops.wm.open_mainfile(filepath=file)
    layer = MultiresDetailLayer(bpy.data.objects[name])
    layer.update(0.35)
    assert layer.multires.total_levels == 2
    layer.clear()
    assert not layer.obj["_aw_multires_detail_valid"]
mesh = bpy.data.meshes.new("Attachment")
mesh.from_pydata([(0.2, 0.3, 0.1)], [], [])
tag = bpy.data.objects.new("Sample", mesh)
bpy.context.scene.collection.objects.link(tag)
r = transfer_details(
    [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
    [[0, 0, 0], [1, 0, 0], [0, 0, 1]],
    [[0, 1, 2]],
    [tag],
)
np.testing.assert_allclose(tag.data.vertices[0].co, [0.2, -0.1, 0.3], atol=1e-6)
assert r[tag.name]["misses"] == 0
print("Native Multires reopen and attachment passed")
