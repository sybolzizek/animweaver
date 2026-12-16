"""Run via blender -b --factory-startup --python-exit-code 1 -P tests/check_surface_fields.py"""

import sys
from pathlib import Path
import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators import surface_fields as sf

bpy.ops.mesh.primitive_cube_add()
cube = bpy.context.object
cube.scale.x = -1
bpy.ops.mesh.primitive_cube_add(location=(2.025, 0, 0))
other = bpy.context.object
bpy.context.view_layer.update()
p, f = sf.snapshot(cube)
data = sf.bake(
    cube,
    lambda x: {"close": sf.field_range(x["contact_distance"], 0.05, 0)},
    neighbors=[other],
    rest=p * 0.5,
    feature_angle=1,
)
assert np.all(data["curvature"] > 0)
assert np.all(sf.measure(p, f[:, ::-1])["curvature"] < 0)
np.testing.assert_allclose(data["strain"], 1)
np.testing.assert_allclose(data["edge_distance"], 0)
np.testing.assert_allclose(data["contact_distance"][p[:, 0] > 0], 0.025, atol=1e-6)
assert len(cube.data.attributes["aw_close"].data) == 8


ray = sf.probes([[1, 0, 0]], [[1, 0, 0]], sf.surface_tree(p, f))
assert ray["thickness_valid"][0] == 1
np.testing.assert_allclose(ray["thickness"], 2, atol=1e-5)
assert ray["occlusion"][0] == 0
print("surface checks passed")
