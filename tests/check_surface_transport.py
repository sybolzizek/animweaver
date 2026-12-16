import unittest
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.surface_transport import Surface


class Transport(unittest.TestCase):
    def setUp(self):
        p = np.array([[0, 0, 1], [-1, 0, 0], [1, 0, 0]], float)
        self.net = Surface(np.vstack([p, p + [0, 1e-6, 0]]), [[0, 1, 2], [3, 4, 5]])
        self.m = np.array([1.0, 0, 0, 0, 0, 0])

    def test_split(self):
        r = self.net.runoff(self.m, retention=0)
        np.testing.assert_allclose(r["pooled"], [0, 0.5, 0.5, 0, 0, 0])
        np.testing.assert_allclose(
            self.net.runoff(self.m, gravity=[0, 0, 1])["pooled"], self.m
        )

    def test_barrier(self):
        k = [1, 0, 1, 1, 1, 1]
        np.testing.assert_allclose(
            self.net.runoff(self.m, retention=0, permeability=k)["pooled"],
            [0, 0, 1, 0, 0, 0],
        )
        self.assertEqual(self.net.diffuse(self.m, 10, permeability=k)[1], 0)

    def test_absorb(self):
        r = self.net.runoff(self.m, retention=2)
        self.assertAlmostEqual(r["deposit"][0], 1 - np.exp(-2 * np.sqrt(2)))
        self.assertAlmostEqual(r["deposit"].sum() + r["pooled"].sum(), 1)

    def test_diffusion(self):
        a = self.net.diffuse(self.m, 100)
        np.testing.assert_allclose(a, [1 / 3, 1 / 3, 1 / 3, 0, 0, 0])
        rng = np.random.default_rng(22)
        g = Surface(rng.random((18, 3)), [[0, i, i + 1] for i in range(1, 17)])
        np.testing.assert_allclose(g.diffuse(g.area, 10), g.area)
        m = rng.random(18)
        a = g.diffuse(m, 30)
        self.assertTrue((a >= 0).all())
        self.assertAlmostEqual(a.sum(), m.sum())
        r = g.runoff(a, retention=rng.random(18))
        self.assertAlmostEqual(r["deposit"].sum() + r["pooled"].sum(), m.sum())


if __name__ == "__main__":
    unittest.main()
