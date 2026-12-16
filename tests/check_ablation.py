"""Synthetic controls for visibility, localized exchange and known error."""

import cv2
import numpy as np
from scipy.sparse import eye
from operators.surface_edit.ablation import (
    cross_project,
    view_buffer,
    band_residual,
    exchange,
    surface_error,
)
from operators.surface_edit.sheet import _safe_update

p = np.array([[1, 1, 1], [9, 1, 1], [9, 9, 1], [1, 9, 1]], float)
f = np.array([[0, 1, 2], [0, 2, 3]])
cam = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
mask = np.ones((12, 12), bool)
v = view_buffer(p, f, cam, mask)
shift = cam.copy()
shift[0, 3] = 1
src = view_buffer(p, f, shift, mask)
grid, ok = cross_project(src, v, 0.1)
assert ok[4, 4] and np.allclose(grid[4, 4], [5, 4])
z = src[2].copy()
z[4, 5] -= 0.5
assert not cross_project((*src[:2], z), v, 0.1)[1][4, 4]
mask[4, 5] = False
assert not cross_project(view_buffer(p, f, shift, mask), v, 0.1)[1][4, 4]
img = np.full((12, 12, 3), 50, np.uint8)
a, b = exchange(img, img * 3, mask)
assert (a[4, 5] == 50).all() and (b[4, 5] == 150).all()
assert (a[4, 4] == 150).all() and (b[4, 4] == 50).all()
assert (
    np.nanmax(band_residual(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), a[:, :, 0], mask))
    < 1e-6
)
r = surface_error(p, p + [3, 0, 4], f, {"all": np.ones(len(p), bool)}, units=2)["all"]
assert (
    np.allclose(r["plane"], 8)
    and np.allclose(r["point"], 10)
    and np.allclose(r["normal_deg"], 0)
)
trace = {}
_safe_update(
    p,
    f,
    np.tile([1.0, 0, 0], (4, 1)),
    np.zeros(4),
    eye(4, format="csc"),
    np.array([20.0, 0, 0, 0]),
    np.arange(4),
    np.full(4, 15.0),
    0.8,
    trace=trace,
)
assert trace["requested_step"] == 15.0 and trace["initial_bad_faces"] > 0
print("Ablation checks passed")
