"""Blender check for signed panels, live sockets and pose inheritance."""

import bpy
import numpy as np
from operators import registered_plates as plates, look_response as lr
from operators.surface_panels import grid
from operators.pocket_prop import finish

p, f = grid(np.linspace(-0.08, 0.08, 42), np.linspace(-0.051, 0.051, 34))
p[:, 2] = -0.72 * p[:, 0] ** 2
mesh = bpy.data.meshes.new("Curved stock")
mesh.from_pydata(p, [], f)
base = bpy.data.objects.new("Support", mesh)
s = bpy.context.scene
s.collection.objects.link(base)
group = base.vertex_groups.new(name="Articulation")
group.add(list(range(len(p))), 1.0, "REPLACE")
base.location = (1, 2, 3)
bpy.ops.object.armature_add()
arm = bpy.context.object
arm.data.bones[0].name = "Articulation"
base.modifiers.new("Rig", "ARMATURE").object = arm
bpy.context.view_layer.update()
uv = mesh.uv_layers.new(name="Metal")
for loop in mesh.loops:
    uv.data[loop.index].uv = p[loop.vertex_index, :2] * 3 + 0.5
img = bpy.data.images.new("Test chart", width=2, height=2, float_buffer=True)
img.pixels[:] = [0, 0, 0, 1, 1, 0, 0, 1] * 2
rgb = plates.registered_rgb(base, img, "Metal")
np.testing.assert_allclose(rgb[:, 0], p[:, 0] * 6 + 0.5, atol=1.0e-6)
base.shape_key_add(name="Rest", from_mix=False)
key = base.shape_key_add(name="Seated", from_mix=False)
for pt in key.data:
    pt.co.z += 0.003
plates.fair_base(base)
mat = finish("Test material", (0.07, 0.08, 0.093), 0.97, 0.31)
t = mat.node_tree
bump = lr.node(t, "Bump", Strength=0.8)
lr.remap_value(bump.inputs["Strength"], 0.5)
assert abs(bump.inputs["Strength"].default_value - 0.4) < 1.0e-6
source = lr.node(t, "Value")
t.links.new(source.outputs[0], bump.inputs["Strength"])
lr.remap_value(bump.inputs["Strength"], 0.2)
linked = lr.source(bump.inputs["Strength"]).node
assert linked.type == "MATH" and abs(linked.inputs[1].default_value - 0.2) < 1.0e-6
assert lr.source(linked.inputs[0]).node == source
panels = plates.laminate(base, abs(rgb[:, 0] - 0.5) - 0.1, "Panel", [mat])
assert len(panels) == 2
assert not plates.laminate(base, -np.ones(len(p)), "Empty", [mat])
arm.pose.bones["Articulation"].location.y = 0.01
key.value = 0.47
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
for obj in panels:
    assert obj.matrix_world == base.matrix_world
    assert obj.modifiers["Rig"].object == arm
    slide = obj.data.shape_keys.key_blocks["Seated"]
    assert abs(slide.value - 0.47) < 1.0e-5
    assert abs(slide.data[0].co.z - obj.data.vertices[0].co.z - 0.003) < 1.0e-6
    assert all(
        abs(obj.vertex_groups["Articulation"].weight(v.index) - 1) < 1e-6
        for v in obj.data.vertices
    )
    ev = obj.evaluated_get(dg)
    assert len(ev.data.vertices) >= len(obj.data.vertices) * 2
    print(obj.name, len(obj.data.vertices), len(ev.data.polygons), "faces")
print("Registered panel checks passed")
