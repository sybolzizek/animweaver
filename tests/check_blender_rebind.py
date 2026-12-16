import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators/surface_edit"))
from blender_rebind import SurfaceSampler

s = SurfaceSampler([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
a = np.array([[[0.2, 0.4, 0.2], [0.2, 0.6, 0.7], [0.2, 0.8, 0.8]]])
binding = s.bind(a[:, 0])
np.testing.assert_allclose(s.sample(binding, np.array([0, 1, 2])), [1], atol=1e-6)
x, n = s.rebind(a, fade=0.5, clearance=0.02)
np.testing.assert_allclose(x[:, 0], [[0.2, 0.4, 0.02]], atol=1e-6)
np.testing.assert_allclose(x[:, 1:], a[:, 1:])
np.testing.assert_allclose(n, [[0, 0, 1]])
try:
    s.bind(a[:, 0], max_distance=0.1)
except ValueError:
    pass
else:
    raise AssertionError("missing distance rejection")
print("registration, interpolation and hair roots passed")

rotated = SurfaceSampler([[0, 0, 1], [1, 0, 1], [0, 0, 2]], [[0, 1, 2]])
expected = a[:, :, [0, 2, 1]] * [1, -1, 1] + [0, 0, 1]
np.testing.assert_allclose(s.transport(rotated, a), expected, atol=1e-6)
partial = s.transport(rotated, a, fade=0.45)
np.testing.assert_allclose(partial[:, 0], expected[:, 0], atol=1e-6)
np.testing.assert_allclose(partial[:, -1], a[:, -1])
np.testing.assert_allclose(s.transport(s, a), a)
with np.testing.assert_raises(ValueError):
    s.transport(SurfaceSampler(rotated.p, [[0, 2, 1]]), a)
print("strand transport and orientation passed")
