import unittest
import numpy as np
from operators import surface_finish as sf, tailoring, freeform


class TestFinish(unittest.TestCase):
    def setUp(self):
        u, v = np.mgrid[:6, :6] * 0.1
        self.grid = np.stack([u, v, u * 0], -1)
        self.p, self.f, _ = freeform.sheet(self.grid)

    def test_fair(self):
        self.p[14, 2] = 0.05
        out = sf.fair(self.p, self.f)
        self.assertLess(out[14, 2], 0.05)
        np.testing.assert_allclose(out[:6], self.p[:6])
        np.testing.assert_allclose(sf.fair(self.p, self.f, weight=0), self.p)
        with self.assertRaises(ValueError):
            sf.fair(self.p, self.f, volume=True)

    def test_volume(self):
        p = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
        np.testing.assert_allclose(sf.fair(p, f, sharp=0.3), p)
        q = sf.fair(p, f, volume=True, passes=2)
        self.assertAlmostEqual(np.linalg.det(q[1:] - q[0]), 1.0)

    def test_signed(self):
        p, _ = sf.sculpt(self.p, self.f, {"lift": 0.02, "cut": -0.01}, limit=0.005)
        np.testing.assert_allclose(p[:, 2], 0.005)
        self.assertEqual(sf.profile(0, 0.025, 0.07), 0.07)

    def test_transport(self):
        p = tailoring.Pattern()
        p.panel("piece", self.grid[:, :, :2], self.grid)
        x, _, i = p.join(p.arrays()[1])
        R = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
        x, f, uv, g = sf.render_cache(
            p, [x, x @ R + 0.3], i, sculpt_fn=lambda x, *_: x + [0, 0, 0.023]
        )
        np.testing.assert_allclose(x[1], x[0] @ R + 0.3, atol=1e-6)
        self.assertEqual(g["piece"].shape, (11, 11))
