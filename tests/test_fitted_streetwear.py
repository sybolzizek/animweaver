"""Rest-registration and contact checks independent of the example meshes."""

import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.fitted_streetwear import Hem, pocket_field, seam_band


def shell():
    theta, z = np.mgrid[-np.pi : np.pi : 129j, 0:1:41j]
    radius = 1.0 + 0.18 * (1.0 - z)
    return np.c_[
        (radius * np.cos(theta)).ravel(), (radius * np.sin(theta)).ravel(), z.ravel()
    ]


def test_response():
    p = shell()
    hem = Hem(p)
    rest = hem.pose(hem.fit(np.array([[0.0, 0.4, 0.1]])))
    np.testing.assert_allclose(rest, p, atol=1e-7)
    posed = hem.pose(hem.fit(np.array([[1.35, 0, 0.26]])))
    high = p[:, 2] >= hem.top
    np.testing.assert_allclose(posed[high], p[high])
    np.testing.assert_allclose(posed[p[:, 0] < 0], p[p[:, 0] < 0])
    x = np.argmax(p[:, 0])
    assert posed[x, 0] > p[x, 0] + 0.16 and posed[x, 2] > 0.06
    # Preserve the original fibre length for a conical panel at the hem.
    pivot = np.array([p[x, 0] - hem.top * np.tan(hem.slope[0]), 0.0, hem.top])
    assert abs(np.linalg.norm(posed[x] - pivot) - np.linalg.norm(p[x] - pivot)) < 1e-7


def test_plane_symmetry():
    p = shell()
    hem = Hem(p)
    a = hem.fit(np.array([[-1.35, -0.002, 0.27]]))
    b = hem.fit(np.array([[-1.35, 0.002, 0.27]]))
    np.testing.assert_allclose(a, b, atol=1e-7)
    incline = hem.pose(a)
    np.testing.assert_allclose(incline[:41], incline[-41:], atol=1e-7)


def test_projection():
    block = (
        np.array(np.meshgrid([1.0, 1.1], [-0.44, 0.0, 0.44], [0.27, 0.75]))
        .reshape(3, -1)
        .T
    )
    sign = np.array([-1, 1, 1])
    r = pocket_field(shell(), block)(block)
    left = pocket_field(shell() * sign, block * sign)(block * sign)
    np.testing.assert_allclose(r * sign, left, atol=1e-7)
    assert np.mean(r[block[:, 1] == 0, 0]) > np.mean(r[block[:, 1] != 0, 0])
    assert seam_band(0, 0.1) < 0 < seam_band(0.1, 0.1)


if __name__ == "__main__":
    test_response()
    test_plane_symmetry()
    test_projection()
    print("3 fitted streetwear checks passed")
