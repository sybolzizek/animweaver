import unittest
import numpy as np
from scipy.spatial import ConvexHull
from operators.effort import inertia, reaction, timing, LIMBS
from operators.footwork import rolling_contact


class TestEffort(unittest.TestCase):
    def test_box(self):
        p = np.indices((2, 2, 2)).reshape(3, -1).T * 0.1
        hull = ConvexHull(p)
        t = hull.simplices.copy()
        a, b, c = p[t].transpose(1, 0, 2)
        flip = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0
        t[flip] = t[flip, ::-1]
        names = [key + "." + s for s in "LR" for chain in LIMBS for key in chain]
        pts, m, _ = inertia(p, t, np.zeros((len(names), 2, 3)), names, spacing=0.0031)
        self.assertAlmostEqual(m.sum(), 1.0)
        np.testing.assert_allclose(np.average(pts, axis=0, weights=m), 0.05, atol=0.002)
        np.testing.assert_allclose(
            np.average((pts - 0.05) ** 2, axis=0, weights=m), 0.01 / 12, rtol=0.08
        )

    def test_stance(self):
        p = np.array([[0.0, 0.0, 1.0]])
        contacts = np.array([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]])
        f, _, r = reaction(p, np.array([[0.0, 0.0, 700.0]]), contacts, [0, 1])
        np.testing.assert_allclose(f[:, 2], 350, atol=0.01)
        self.assertLess(np.linalg.norm(r), 0.01)
        f, _, r = reaction(p, np.array([[900.0, 0.0, 700.0]]), contacts, [1, 1])
        self.assertTrue((f[0] == 0).all())
        self.assertLessEqual(np.linalg.norm(f[1, :2]), 0.78 * f[1, 2] + 1e-6)
        self.assertGreater(np.linalg.norm(r), 100)

    def test_timing(self):
        t = timing(dict(force=np.zeros((24, 3)), drive={"A": np.ones(24)}), 24)
        self.assertGreater(len(t), 24)
        self.assertEqual(t[-1], 23)
        self.assertTrue((np.diff(t) > 0).all())

    def test_heel(self):
        p = np.zeros((2, 3, 3))
        p[1, 0] = [0.01, 0, 0.03]
        r = rolling_contact(
            p,
            np.array([[True, True, False], [False, False, True]]),
            np.ones((2, 2), bool),
        )
        self.assertEqual(r["patch_step_max_m"], 0)
