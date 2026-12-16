from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.guided_cloth import drape, mesh_contact

x, y = np.mgrid[-0.2:0.2:7j, -0.2:0.2:7j]
g = np.repeat(np.stack([x, y, 0 * x + 0.15], axis=2)[None], 12, axis=0)
v = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
p = v[None] + np.linspace(0.1, 0.19, len(g))[:, None, None] * np.array([0, 0, 1])
floor = mesh_contact(p, [[0, 1, 2], [0, 2, 3]], [0, 0, 1], gap=0.005, reach=0.2)
a = drape(g, 0, contact=floor)
assert np.all(a[:, :, :, 2] >= p[:, 0, 2, None, None] + 0.00499)
assert abs(a[-1, 2, 2, 2] - 0.195) < 1e-5
try:
    drape(g, 1, contact=floor)
except ValueError as e:
    assert "anchor" in str(e)
else:
    raise AssertionError("anchor conflict not reported")
outer = mesh_contact(
    a.reshape(len(g), -1, 3),
    [[0, 42, 48], [0, 48, 6]],
    [0, 0, 1],
    gap=0.003,
    reach=0.21,
)
b = drape(g, 0, contact=outer)
assert b[-1, 2, 2, 2] > 0.1979
pinned = drape(g, np.arange(7)[:, None] == 0)
np.testing.assert_allclose(pinned[:, 0], g[:, 0])
assert pinned[-1, -1, 3, 2] < 0.08
print("Moving surface, layer separation, pin conflicts, gravity and pinning passed")
