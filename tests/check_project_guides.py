"""Run in background Blender."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators/surface_edit"))
from blender_rebind import SurfaceSampler

v = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
surface = SurfaceSampler(np.vstack((v, v + [0.0, 0.0, 0.6])), [[0, 1, 2], [3, 4, 5]])
camera = np.eye(3, 4)
camera[2] = [0, 0, 0, 1]
xy = np.array([[[0.1, 0.1], [0.2, 0.3], [0.3, 0.4]]])
q = surface.project_guides(xy, camera, [0, 0.1, 0.2])
np.testing.assert_allclose(q[0, :, :2], xy[0], atol=1e-6)
np.testing.assert_allclose(q[0, :, 2], [0.0, -0.1, -0.2], atol=1e-6)
with np.testing.assert_raises(ValueError):
    surface.project_guides(xy + 2, camera)
camera[2, 2] = 0.05
with np.testing.assert_raises(ValueError):
    surface.project_guides(xy, camera)
print("guide projection checks passed")
