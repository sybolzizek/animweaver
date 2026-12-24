"""Independent Blender regression for nonlinear interpolation and crossing classification."""

import sys
from pathlib import Path
import bpy as b, numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.portrait_run import contact_mesh, lid_rig

b.ops.wm.read_factory_settings(use_empty=True)
p = np.array(
    [
        [0.0, 0.0, 0.0],
        [1, 0, 0],
        [0, 1, 0],
        [0.2, 0.2, -1],
        [0.2, 0.2, 1],
        [0.5, 0.2, 0],
    ]
)
f = np.array([[0, 1, 2], [3, 4, 5]])
pairs, _ = contact_mesh.crossings(p, f, [False, True], [0, 0, 1], [[0, 0, 0]])
assert len(pairs) == 1
p[3:, 2] += 2
pairs, _ = contact_mesh.crossings(p, f, [False, True], [0, 0, 1], [[0, 0, 0]])
assert not len(pairs)
b.ops.mesh.primitive_plane_add()
o = b.context.object
base = lid_rig.coords(o.shape_key_add(name="Basis"))
key = o.shape_key_add(name="Close")
d = np.array([np.ones_like(base) * t for t in [0.05, 0.3, 0.4]])
lid_rig.setup(o, o, "Close", d)
for t, expected in [(0, 0.05), (0.5, 0.3), (0.75, 0.35), (1, 0.4)]:
    key.value = t
    b.context.view_layer.update()
    mesh = o.evaluated_get(b.context.evaluated_depsgraph_get()).data
    np.testing.assert_allclose(
        np.array([v.co[:] for v in mesh.vertices]), base + expected, atol=1e-5
    )
print("PASS")
