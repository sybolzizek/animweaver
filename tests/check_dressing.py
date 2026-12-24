from pathlib import Path
import sys, numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.dressing import (
    register_opening,
    open_rim,
    edge_ease,
    under_layer,
    moving_form,
)

p, f = open_rim([0, 0, 1], [0.06, 0.08], [0.04, 0.06], 0.05)
a = p[48:96]
assert np.allclose(register_opening(a, a + [0.03, 0.08, 0.07]), [0.03, 0.08, 0])
assert np.allclose(
    np.cross(p[f[48, 1]] - p[f[48, 0]], p[f[48, 3]] - p[f[48, 0]])[:2], 0
)
q = under_layer(
    [[0.05, 0, 1.001], [0, 0, 1.001]], [0, 0, 1], p, f, gap=0.003, reach=0.02
)
assert np.allclose(q[:, 2], [0.997, 1.001])
flat = np.indices((8, 10)).transpose(1, 2, 0) * 0.01
b = edge_ease(flat, flat[-1], extra=0.004, distribution=np.ones(9), rows=3)
assert np.isclose(np.linalg.norm(np.diff(b[-1], axis=0), axis=1).sum(), 0.094)
assert np.array_equal(b[:-3], flat[:-3])
ob = moving_form("Test", np.stack([p, p + 0.1]), f[:, [0, 1, 2]])
assert ob.data.shape_keys
print("Dressing regression passed")
