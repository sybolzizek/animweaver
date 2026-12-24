import unittest
import numpy as np
from operators.contact_wrap import conform, diffuse


class Contact(unittest.TestCase):
    def setUp(self):
        self.p = np.array(
            [[j * 0.02, 0.0, -i * 0.02] for i in range(5) for j in range(3)]
        )
        self.w = np.eye(15).reshape(5, 3, 15)

    def test_ring(self):
        p = conform(self.p, self.w, [0.04, 0.03], 0.02)
        np.testing.assert_allclose(np.linalg.norm(p[:, :2] / [0.04, 0.03], axis=1), 1)
        for chain in p.reshape(5, 3, 3):
            self.assertGreater(np.linalg.norm(chain[0] - chain[2]), 0.03)

    def test_missing(self):
        self.w[2, 1] = 0
        with self.assertRaises(ValueError):
            conform(self.p, self.w, [0.04, 0.03], 0.02)

    def test_diffusion(self):
        p = np.zeros((6, 3))
        w = np.zeros((5, 3, 6))
        w[0, 0, 0] = 1
        target = p.copy()
        target[0, 0] = 0.1
        result = diffuse(p, target, w, [(0, 1), (1, 2), (3, 4)])
        self.assertEqual(result[0, 0], 0.1)
        self.assertGreater(result[1, 0], result[2, 0])
        np.testing.assert_array_equal(result[3:], 0)


class EdgeProjection(unittest.TestCase):
    def test_strain(self):
        from operators.contact_wrap import limit_stretch

        p = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
        q = p.copy()
        q[1, 0] = 59.0
        fit = limit_stretch(p, q, [(0, 1)])
        self.assertLessEqual(np.linalg.norm(fit[1] - fit[0]), 1.15001)
        np.testing.assert_allclose(fit.mean(0), q.mean(0))
        np.testing.assert_allclose(fit[2], q[2])
