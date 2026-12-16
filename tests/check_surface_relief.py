"""Blender background regression for signed relief."""

import sys
from pathlib import Path
import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators import surface_relief as sr, surface_fields as sf

p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
f = [[0, 1, 2]]
np.testing.assert_allclose(sf.field_range([1, 2], [0, 3], [2, 1]), [0.5, 0.5])
q, d = sr.displace(p, f, gain=[1, 0, 0], loss=[0, 2, 0], limit=0.5)
np.testing.assert_allclose(q[:, 2], [0.5, -0.5, 0])
q, d = sr.displace(p, f, gain=[3, 0, 0], direction=(1, 0, 0))
assert d["limited"][0] > 0 and q[0, 0] < 1
bpy.ops.mesh.primitive_plane_add()
ob = bpy.context.object
ob.scale = (-2, 1, 3)
bpy.context.view_layer.update()
key, fields = sr.shape(ob, gain=0.21)
np.testing.assert_allclose([v.co.z for v in key.data], 0.07, atol=1e-6)
np.testing.assert_allclose([v.co.z for v in ob.data.vertices], 0)
print("Relief checks passed")
