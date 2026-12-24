import bpy
import numpy as np
from operators.groom_balance import ground
from operators.groom_finish import read_uniform
from operators.partner_capture import render_groom

s = bpy.context.scene
g = bpy.data.collections.new("05 | Groom")
s.collection.children.link(g)
p = np.empty((12, 32, 3), "f")
p[:, :, :2] = np.random.default_rng(5).uniform(-0.012, 0.012, p[:, :, :2].shape)
p[:, :, 2] = np.linspace(0.25, -0.33, 32)
h = bpy.data.hair_curves.new("test")
h.add_curves([32] * 12)
h.attributes["position"].data.foreach_set("vector", p.ravel())
h.attributes.new("radius", "FLOAT", "POINT").data.foreach_set(
    "value", np.full(p.shape[0] * p.shape[1], 0.0006, "f")
)
ob = bpy.data.objects.new("test", h)
g.objects.link(ob)
ob.location = (1.0, 0.42, 0.019)
ob.rotation_euler = (0.44, 0.23, 0.03)
ob.scale = (1, 1, 1.1)
ground(s, floor=0.03, gap=0.002, softness=0.015)
render_groom(ob, ratio=0.24, points=32)
for z in [0.019, 0.10, 0.56]:
    ob.location.z = z
    bpy.context.view_layer.update()
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    m = np.asarray(ob.matrix_world)

    def co(o):
        return read_uniform(o)[0].reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]

    b = co(ob)
    q = co(ev)
    print(
        "z",
        z,
        "z bounds",
        q[:, 2].min(),
        q[:, 2].max(),
        "XY error",
        abs(q[:, :2] - b[:, :2]).max(),
    )
    assert np.all(q[:, 2] > 0.031999)
    assert np.allclose(q[:, :2], b[:, :2], atol=1.0e-5)
    assert np.array_equal(q[b[:, 2] > 0.047], b[b[:, 2] > 0.047])
print("Ground OK")
