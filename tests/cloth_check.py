import bpy as b
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.tailoring import Pattern

b.ops.wm.read_factory_settings(use_empty=True)
pat = Pattern()
x, y = np.mgrid[0:0.25:6j, 0:0.5:11j]
a = pat.panel("A", np.stack([x, y], 2), np.stack([x, 0 * y, y], 2))
c = pat.panel("B", np.stack([x + 0.4, y], 2), np.stack([x + 0.34, 0 * y, y], 2))
pat.sew(a[-1], c[0])
ob, mod = pat.cloth("Check", {i: 1 for i in a[0]}, self_collision=False)
b.context.scene.frame_set(1)
q = ob.evaluated_get(b.context.evaluated_depsgraph_get())
np.testing.assert_allclose(
    np.array([v.co[:] for v in q.data.vertices]), pat.arrays()[1], atol=1e-6
)
for f in range(1, 31):
    b.context.scene.frame_set(f)
p = np.array(
    [
        v.co[:]
        for v in ob.evaluated_get(b.context.evaluated_depsgraph_get()).data.vertices
    ]
)
gap = np.linalg.norm(p[a[-1]] - p[c[0]], axis=1).mean()
print("GAP", gap)
assert gap < 0.04
