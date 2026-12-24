import unittest
import numpy as np
from operators.tailoring import Pattern
from operators.sewn_motion import weld_cache, sample_grid
from operators.armhole import dome
from operators.socket_fit import tuck


class MovingCloth(unittest.TestCase):
    def test_weld_animation(self):
        p = Pattern()
        u, v = np.mgrid[0:1:4j, 0:1:5j]
        xyz = np.stack([u, v, 0 * u], 2)
        a = p.panel("a", xyz[:, :, :2], xyz)
        b = p.panel("b", xyz[:, :, :2], xyz + [1.2, 0, 0])
        p.sew(a[-1], b[0])
        _, q, _, _, _ = p.arrays()
        points, faces, ids = weld_cache(p, [q, q * 2])
        np.testing.assert_array_equal(ids[a[-1]], ids[b[0]])
        np.testing.assert_allclose(points[1, ids[a[-1]], 0], 2.2)
        self.assertEqual(faces.max() + 1, points.shape[1])
        q[0] = np.nan
        with self.assertRaises(ValueError):
            weld_cache(p, [q])

    def test_trim(self):
        x = np.arange(2 * 8 * 4 * 3).reshape(2, 8, 4, 3)
        np.testing.assert_allclose(sample_grid(x, 1.0, 1.0), x[:, 0, -1])
        np.testing.assert_allclose(
            sample_grid(x, 1.0, 0.5, False), x[:, -1, 1:3].mean(1)
        )
        np.testing.assert_allclose(sample_grid(x, -0.0625, 0), x[:, [0, -1], 0].mean(1))

    def test_cap(self):
        x = np.random.default_rng(0).normal(size=(3, 12, 16, 3))
        a = dome(x, [0, 0, 0], [0.09, 0.08, 0.07])
        self.assertTrue(np.isfinite(a).all())
        np.testing.assert_allclose(a[:, :, 9:], x[:, :, 5:])

    def test_socket(self):
        p = np.array([[2, 0, 2], [3, 0, 0], [0, 0, 0.0]])
        q = tuck(p, start=1, end=0.2, center=[0, 0], radii=[1, 1], extension=0.1)
        np.testing.assert_allclose(q, [[2, 0, 2], [1, 0, -0.1], [0, 0, -0.1]])

    def test_contact_chain(self):
        try:
            from scipy import optimize

            self.assertTrue(callable(optimize.least_squares))
        except ImportError:
            self.skipTest("needs scipy")
        from operators.contact_chains import fit_contacts

        c = np.array([[[0, 0, 0], [0, 0, 1.0]]])
        goal = c + [0.1, 0, 0.1]
        x, *_ = fit_contacts(
            c,
            np.eye(3),
            np.zeros(3),
            goal,
            np.full((1, 2), 10.0),
            np.eye(3)[None, None],
            np.ones((1, 1, 3)),
        )
        np.testing.assert_allclose(x, goal, atol=1e-4)
