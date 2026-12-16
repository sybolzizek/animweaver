import sys
from pathlib import Path
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.native_drape import simulate, collision_set, outward

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_plane_add(size=3)
ground = bpy.context.object
coll = collision_set([ground], "Test")
x, y = np.mgrid[-0.2:0.2:8j, -0.2:0.2:8j]
g = np.repeat(np.stack([x, y, x * 0 + 0.1], 2)[None], 15, axis=0)
g[:, :, :, 0] += np.linspace(0, 0.03, len(g))[:, None, None]
i = np.arange(64).reshape(8, 8)[:-1, :-1].ravel()
f = np.c_[i, i + 8, i + 9, i + 1]
a = simulate(g, f, np.arange(8)[:, None] == 0, coll)
print(a[-1, 0, 0], a[-1, -1, 0], a.min((0, 1, 2)))
assert np.max(abs(a[:, 0] - g[:, 0])) < 0.002
assert a[-1, -1, 0, 2] < 0.09
tree = BVHTree.FromObject(ground, bpy.context.evaluated_depsgraph_get())
p = outward(
    g[0].reshape(-1, 3) - [0, 0, 0.13], [0, 0, 1], tree, gap=0.003, reach=0.2, faces=f
)
assert np.min(p[:, 2]) > 0.0029

from operators.native_drape import relax_contact

rest = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
q, report = relax_contact(
    rest * [1.5, 1, 1], rest, [[0, 1, 2, 3]], lambda x: x, pins=[1, 0, 0, 1]
)
assert report["excess_edges"] == 0
assert np.allclose(q[[0, 3]], rest[[0, 3]])
q, report = relax_contact(
    rest, rest, [[0, 1, 2, 3]], lambda x: np.maximum(x, [0, 0, 1]), pins=[1, 1, 1, 1]
)
assert report["pin_conflict"] == 1
print("contact relaxation passed")
