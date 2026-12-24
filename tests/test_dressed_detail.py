import unittest
import numpy as np
from operators.dressed_detail import wrinkles


class Detail(unittest.TestCase):
    def test_anchor_and_strain(self):
        u, v = np.mgrid[0:24, 0:24]
        ids = np.arange(u.size).reshape(u.shape)
        e = np.vstack([np.c_[a[:-1].ravel(), a[1:].ravel()] for a in [ids, ids.T]])
        x = np.c_[u.ravel(), v.ravel(), u.ravel() * 0] * 0.01
        n = np.tile([0.0, 0.0, 1.0], (len(x), 1))
        h = wrinkles(
            x,
            n,
            e,
            [x, x + [1.0, 2.0, 3.0], x * [1, 0.74, 1]],
            0.014,
            0.008,
            0.1,
            guard=(x[:, 0] > 0),
        )
        np.testing.assert_allclose(h[0], h[1], atol=1e-9)
        self.assertLessEqual(abs(h).max(), 0.008)
        self.assertGreater(abs(h[2]).mean(), abs(h[0]).mean())
        self.assertFalse(h[:, x[:, 0] == 0].any())
