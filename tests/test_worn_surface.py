from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.worn_surface import chart_field, normals
from operators.reference_volume import normals as volume_normals


def test_chart():
    image = np.array([[[1, 0], [0, 1]], [[1, 0], [0, 1]]], dtype="f")
    a = np.tile([0, 0, 1], (2, 2, 1))
    b = np.tile([1, 0, 3], (2, 2, 1))
    missing = np.tile([-1, 0, 100], (2, 2, 1))
    out, wt = chart_field(image, [a, b, missing], (8, 9))
    np.testing.assert_allclose(out[..., 0], 0.25)
    np.testing.assert_allclose(out[..., 1], 0.75)
    np.testing.assert_allclose(wt, 4)
    out, wt = chart_field(image, [missing], (5, 4))
    assert not out.any() and not wt.any()
    with np.testing.assert_raises(ValueError):
        chart_field(image, [-b], (3, 3))
    assert normals is volume_normals
    n = normals([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    np.testing.assert_allclose(n[:, 2], 1)


def test_response():
    from operators.worn_surface import panel_strain, relief_hint

    y, x = np.indices((16, 8))
    g = np.stack([x, y, 0 * x], axis=2).astype(float)
    posed = g @ np.array([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]]) + 5
    np.testing.assert_allclose(panel_strain(g, posed), 0)
    posed[:, :, 0] *= 0.7
    np.testing.assert_allclose(panel_strain(g, posed), -0.3)
    np.testing.assert_allclose(panel_strain(g, posed, axis=1), 0)
    with np.testing.assert_raises(ValueError):
        panel_strain(g * 0, g)
    gray = np.zeros((128, 64), "f")
    gray[:64] = 0.8
    valid = np.ones_like(gray)
    h = relief_hint(gray, valid)
    assert h[63, 32] > 0 and np.max(abs(h)) <= 1
    assert not relief_hint(gray, valid * 0).any()
    np.testing.assert_allclose(relief_hint(valid, valid), 0, atol=1e-6)


if __name__ == "__main__":
    test_chart()
    test_response()
    print("chart blending ok")
