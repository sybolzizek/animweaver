import unittest
import numpy as np
from operators.asset_skin import consensus, relief, continuous
from operators.reference_volume import View, normals


class Skin(unittest.TestCase):
    def setUp(self):
        self.p = np.array(
            [
                [-0.6, -0.6, 0],
                [0.6, -0.6, 0],
                [0.6, 0.6, 0],
                [-0.6, 0.6, 0],
                [0, 0, 0.0],
            ]
        )
        self.f = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
        y, x = np.indices((80, 80))
        mask = np.hypot(x - 40, y - 40) < 38
        self.views = [
            View(mask, [[40, 0, 0, 40], [0, -40, 0, 40]]),
            View(mask, [[39, 0, 8, 40], [0, -40, 0, 40]]),
        ]
        self.image = np.full((80, 80, 3), 130, "uint8")
        self.image[:, 38:43] = 27

    def test_multiview(self):
        p, f = self.p, self.f
        single = consensus(p, normals(p, f), self.views[:1], [self.image], (p, f))
        self.assertFalse(single["support"].any())
        obs = consensus(p, normals(p, f), self.views, [self.image] * 2, (p, f))
        self.assertLess(obs["medium"][4], 0)
        q, fields = relief(p, f, np.array([0.0, 0.0, 0.0, 0.0, 1.0]), obs, scale=0.01)
        self.assertLess(q[4, 2], 0)
        np.testing.assert_array_equal(q[:4], p[:4])
        self.assertGreater(fields["rough"][4], 0.41)
        np.testing.assert_allclose(fields["relief"], q[:, 2])

    def test_lock(self):
        np.testing.assert_array_equal(
            continuous(self.p, self.f, np.zeros(5), limit=0.01), self.p
        )
        with self.assertRaises(ValueError):
            continuous(self.p, self.f, np.ones(5) * 2, limit=0.01)

    def test_paint_is_not_depth(self):
        from operators.asset_skin import corroborate

        delta = np.full(len(self.p), 0.003)
        for sign in (0, -1, 1):
            q, _ = corroborate(
                self.p, self.f, delta, sign * delta, np.ones_like(delta), scale=0.01
            )
            np.testing.assert_allclose(q[:, 2], delta * max(0, sign))
