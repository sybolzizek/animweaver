from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators import reference_fields as rf, tube_drape as td
from operators.portrait_run.optical_check import below_margin, ownership


def test_projection():
    mask = np.zeros((12, 14), bool)
    mask[5:9, 4:9] = True
    assert below_margin(mask, [[10, 6], [2, 6]], 1) == dict(pixels=5, max_px=2.0)
    M = np.array([[1.0, 0, 0, 0], [0, -1.0, 0, 0]])
    v = np.array([[0.0, 0, 0], [1, 0, 0], [0, -1, 0]])
    p = np.vstack([v, v + [0, 0, 1]])
    f = np.arange(6).reshape(2, 3)

    def raster(uv, w, h, z):
        return np.full((h, w), z.max())

    assert ownership(p, f, [0, 1], M, (3, 2), raster).all()
    assert not ownership(p, f, [1, 0], M, (3, 2), raster).any()
    field = np.zeros((20, 20, 2))
    field[..., 0] = 1.0
    g = np.array([[[1, -1, 0], [2, -2, 1], [3, -3, 1], [4, -4, 2]]], float)
    q = rf.guide_field(g, M, field)
    np.testing.assert_allclose(q[:, 0], g[:, 0])
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(q, axis=1), axis=2),
        np.linalg.norm(np.diff(g, axis=1), axis=2),
    )
    assert q[0, -1, 1] > g[0, -1, 1]
    rgb = np.full((30, 30, 3), 115, np.uint8)
    rgb[:10] = 0
    _, a, b, _, w = rf.bands(rgb, (rgb[:, :, 0] > 0).astype(float), 3)
    assert np.max(np.abs(a * w)) + np.max(np.abs(b * w)) < 1e-5


def test_tube():
    z, a = np.meshgrid(np.linspace(0, 1, 11), np.arange(12) * np.pi / 6, indexing="ij")
    g = np.stack([np.sin(a), np.cos(a), z], 2)[None]
    pattern, _, guides = td.split_grid(g)
    np.testing.assert_allclose(pattern.arrays()[1], guides[0])
    assert len(pattern.stitches) == 22
    np.testing.assert_allclose(td.wrinkle_delta(g + 0.1, g, 0.02), 0, atol=1.0e-8)
    assert np.linalg.norm(td.transfer(g, 19, 22, 0.004), axis=3).max() < 0.004001


if __name__ == "__main__":
    test_projection()
    test_tube()
    print("PASS")
