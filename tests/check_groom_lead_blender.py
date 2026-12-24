"""Prepend a short take to two bound hair layers, keeping the original cut."""

import bpy
import numpy as np
from operators.groom_balance import lead
from operators.guide_inertia import carrier, transfer
from operators.groom_finish import read_uniform

s = bpy.context.scene
g = bpy.data.collections.new("Guide test")
s.collection.children.link(g)
bpy.ops.object.armature_add(enter_editmode=True)
rig = bpy.context.object
s["aw_actor"] = rig.name
rig.data.edit_bones[0].name = "head"
for side, x in (("L", 0.03), ("R", -0.03)):
    eye = rig.data.edit_bones.new("eye." + side)
    eye.head = (x, 0, 1)
    eye.tail = (x, -0.01, 1)
bpy.ops.object.mode_set(mode="OBJECT")

count, knots = 7, 20
old = np.zeros((2, 2 * knots, 3), "f")
old[:, knots - 1, 0] = [0.01, 0.02]
old[:, -1, 0] = [-0.02, -0.01]
bank = carrier(s, [8, 9], old)
for layer, extent in enumerate([0.18, 0.08]):
    h = bpy.data.hair_curves.new("Fibre")
    h.add_curves([knots] * count)
    p = np.zeros((count, knots, 3), "f")
    p[:, :, 0] = np.linspace(-0.02, 0.02, count)[:, None]
    p[:, :, 2] = np.linspace(0.24, 0.24 - extent, knots)
    h.attributes["position"].data.foreach_set("vector", p.ravel())
    h.attributes.new("radius", "FLOAT", "POINT").data.foreach_set(
        "value", np.full(count * knots, 0.0005, "f")
    )
    ob = bpy.data.objects.new("Hair", h)
    g.objects.link(ob)
    ob.parent, ob.parent_type, ob.parent_bone = rig, "BONE", "head"
    transfer(bank, ob, np.full(count, layer * knots, "i"), knots)

times = np.arange(7)
tracks = {
    "time": times,
    "A:matrix": np.broadcast_to(np.eye(3), (7, 3, 3)),
    "A:eyes": np.stack([times * 0.03, times * 0.0, times * 0.0 + 1], 1),
}
stats = lead(s, tracks, collection=g.name)
assert len(stats) == 2 and rig.data.pose_position == "POSE"
for k in (3, 7, 8, 9):
    s.frame_set(k)
    for i, ob in enumerate(g.objects):
        evaluated = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
        offsets = read_uniform(evaluated)[0] - read_uniform(ob)[0]
        np.testing.assert_array_equal(offsets[:, 0], 0)
        if k >= 8:
            expected = old[k - 8, i * knots : (i + 1) * knots]
            np.testing.assert_allclose(offsets[0], expected, atol=1.0e-6)
        else:
            assert np.all(offsets[:, -1, 0] < -1.0e-4)
print("Bound guide handoff OK")
