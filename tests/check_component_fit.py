"""CPU-only regressions for patch composition, shell motion, diagnostics, strand direction."""

import numpy as np
from operators.surface_edit import (
    OpticalAssembly,
    fit_components,
    compose_patches,
    coverage_report,
    guide_chords,
)
from operators.surface_edit.projection import project_camera
from scipy.spatial.transform import Rotation

p = np.array([[-0.3, 0, 1], [0.3, 0, 1], [0, 0.4, 1], [0, -0.4, 1.0]])
f = np.array([[0, 1, 2], [1, 0, 3]])
camera = np.array([[40.0, 0, 0, 80], [0, 40, 0, 80], [0, 0, 0, 1]])
angle = camera.copy()
angle[0, :3] = [32.0, 0, 24.0]
D = np.zeros((4, 3, 2))
D[:, 0, 0] = 1
D[2:, 1, 1] = [1, -1]
xx, yy = np.meshgrid(np.linspace(-0.65, 0.65, 25), np.linspace(-0.65, 0.65, 25))
shell = np.c_[xx.ravel(), yy.ravel(), np.sqrt(1 - xx**2 - yy**2).ravel()]
markers = np.array([[0, 0, 1], [-0.3, 0, 0.95], [0.3, 0, 0.95], [0, 0.25, 0.97]])
eye = OpticalAssembly(
    np.zeros(3),
    np.array([0, 0, 1]),
    shell,
    markers,
    np.arange(4),
    [0.2, 0.2, 0.2, 0.3, 0.3, 0.15, 0.2],
    1.0,
    0.0,
    0.01,
)
true = np.array([0.04, -0.01, 0, 0.075, -0.04, -0.03, 0.08])
dest = eye.transform(markers, true)
np.testing.assert_allclose(eye.transform(markers, np.zeros(7)), markers)
# Check the NumPy-only Blender writer against scipy's rotation convention.
tilt = true.copy()
tilt[6] = 0
R = Rotation.from_rotvec([0.04, 0.075, 0]).as_matrix()
np.testing.assert_allclose(
    eye.transform(markers, tilt), true[:3] + 0.97 * (markers @ R.T), atol=1e-9
)
np.testing.assert_allclose(
    np.linalg.norm(dest - true[:3], axis=1), 0.97 * np.linalg.norm(markers, axis=1)
)
obs = []
for cam in (camera, angle):
    for name, pts in [("skin", p + D @ np.array([0.03, -0.04])), ("optics", dest)]:
        obs.append((cam, name, np.arange(4), project_camera(pts, cam)[0], 1.0))
a = fit_components(p, f, D, [0.1, 0.1], obs, assembly=eye, prior=0.02)
assert a["report"]["loss_after"] < 0.01 * a["report"]["loss_before"]
assert a["report"]["shell"]["worst_new_penetration"] < 0.01
assert np.linalg.norm(a["optical"]) > 0.05
for cam in (camera, angle):
    np.testing.assert_allclose(
        project_camera(eye.transform(markers, a["optical"]), cam)[0],
        project_camera(dest, cam)[0],
        atol=0.1,
    )
# Subpixel agreement need not identify the true radius. Check ground truth
# recovery separately with precise observations, retaining contact penalties.
precise = fit_components(
    p,
    f,
    D,
    [0.1, 0.1],
    [(m, k, j, v, 10 * w) for m, k, j, v, w in obs],
    assembly=eye,
    prior=0.02,
)
np.testing.assert_allclose(precise["optical"], true, atol=0.001)
np.testing.assert_allclose(eye.transform(markers, precise["optical"]), dest, atol=0.003)
np.testing.assert_allclose(a["controls"], [0.03, -0.04], atol=0.001)
# The second patch's fixed rim must not wipe out the first patch.
q, _ = compose_patches(
    p,
    f,
    [
        (np.array([0, 1]), p[:2] + [0, 0.02, 0]),
        (np.array([1, 2]), p[1:3] + [[0, 0, 0], [0, 0, 0.01]]),
    ],
)
np.testing.assert_allclose(q[1], p[1] + [0, 0.02, 0])
with np.testing.assert_raises(ValueError):
    compose_patches(p, f, [([0], p[[1]])])
with np.testing.assert_raises(ValueError):
    fit_components(p, f, D, [0.1, 0.1], obs)
report = coverage_report(
    p,
    q,
    np.array([True, True, True, False]),
    np.ones(4, bool),
    {"all": np.ones(4, bool)},
    rejections={"locked": np.arange(4) == 3},
)["all"]
assert (report["changed"], report["observed_locked"], report["rejected"]["locked"]) == (
    3,
    1,
    1,
)
hair = guide_chords([[[0, 1], [1, 2], [2, 1]]], [[3, 0]], [[3, 4]])
np.testing.assert_allclose(hair, [[[3, 0], [2, 2], [3, 4]]])
# A reversed triangle triggers joint backtracking.
D = np.zeros((4, 3, 1))
D[2, 1, 0] = -1
b = fit_components(p, f, D, [1.0], [(camera, "skin", [2], [[80, 60]], 1.0)])
assert 0 < b["report"]["attempts"][-1]["fraction"] < 1
assert b["report"]["loss_after"] < b["report"]["loss_before"]
print("component checks passed")
