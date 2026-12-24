"""Run with Blender --background --factory-startup --python-exit-code 1 -P."""
from pathlib import Path
import sys
import numpy as np
import bpy
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.guide_motion import layered_follow
from operators.worn_cage import shared_lattice

targets = np.zeros((36, 2, 3, 3))
targets[:, 1, :, 0] += .02
targets[4:, :, :, 1] = .12
motion = layered_follow(targets, [0, 1, 1], [[.1], [.9]], tied=[0, 1, 0])
assert np.allclose(motion[0], targets[0])
assert np.allclose(motion[:, :, 0], targets[:, :, 0])
assert np.allclose(motion[:, 1, 1] - motion[:, 0, 1], [.02, 0, 0])
assert motion[4, 0, 2, 1] > motion[4, 1, 2, 1]
assert np.max(np.abs(motion[-1] - targets[-1])) < .001
try:
    layered_follow(targets, [0, 2, 1], .2)
except ValueError:
    pass
else:
    raise AssertionError("Invalid release accepted")

bpy.ops.mesh.primitive_cube_add(size=.5)
a = bpy.context.object
b = a.copy()
b.data = a.data.copy()
bpy.context.scene.collection.objects.link(b)
cage, keys = shared_lattice([a,b], [[-1]*3,[1]*3],
                            {"rise": lambda p: np.zeros_like(p)+[0,0,.04]})
keys["rise"].value = .5
cage.hide_set(True)
dg = bpy.context.evaluated_depsgraph_get()
for obj in (a,b):
    assert np.isclose(obj.evaluated_get(dg).data.vertices[0].co.z, -.23)
print("Layered motion and shared cage OK")

from operators.guide_motion import bundle_reserve
base = np.zeros((3, 4, 3))
children = np.zeros((2, 4, 3))
children[0, 1, 1] = .012
children[1, 2, 1] = -.007
reserve = bundle_reserve(base, children, [.25, 1.], axis=1, outside=-1, quantile=1)
assert np.allclose(reserve[:, 1], [.012,.012,0]) and not reserve[:, 2].any()
reserve = bundle_reserve(base, children, [.25, 1.], axis=1, outside=1, quantile=1)
assert np.allclose(reserve[:, 2], [0,.007,.007])
print("Bidirectional bundle margins OK")
