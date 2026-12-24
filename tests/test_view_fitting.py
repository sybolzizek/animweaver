from pathlib import Path
import sys, numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.portrait_run import lid_contact as lc, reflectance
from operators.multiview_groom import HairView, bundles, surface_samples


def test_lid():
    rest = np.array([[0, 0, 12.6], [2, 0, 12.5], [1, 2, 12.7], [0, 0, 4.0]], float)
    f = np.array([[0, 1, 2], [0, 2, 3]])
    v = lc.envelope(rest, rest, f, np.zeros(3), 13, np.array([0, 1]))
    assert (np.linalg.norm(v[:3], axis=1) >= 13.47).all()
    np.testing.assert_allclose(v[3], rest[3])
    np.testing.assert_allclose(lc.follow(rest, rest, np.ones_like(rest)), rest + 1)


def test_views():
    y, x = np.mgrid[-0.5:0.5:40j, -0.5:0.5:40j]
    n = np.stack([x, y, np.sqrt(1 - x * x - y * y)], 2)
    im = np.repeat(((np.exp(-0.7 + x * 0.4) - 0.04) * 255)[..., None], 3, axis=2)
    out = reflectance.normalize(im, n, np.ones_like(x))
    assert np.abs(out[:, :, :3]).mean() < 0.01
    view = HairView(
        im, np.ones_like(x, bool), np.array([[1.0, 0, 0, 10], [0, -1, 0, 10]])
    )
    tree = surface_samples(
        np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]), np.array([[0, 1, 2]])
    )
    paths = np.zeros((4, 20, 3))
    paths[:, :, 2] = np.linspace(0.3, 15, 20)
    paths[:, :, 0] = np.arange(4)[:, None] * 0.2
    q, _ = bundles(paths, [view], [0.2], tree, count=2, gap=4)
    assert np.max(tree.query(q[:, 0])[0]) < 1e-6
    assert np.max(tree.query(q[:, -1])[0]) < 7
    assert np.isfinite(q).all()


if __name__ == "__main__":
    test_lid()
    test_views()
    print("PASS")
