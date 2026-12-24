import unittest
import numpy as np
from operators.intent import trajectory, solve, plans


class TestIntent(unittest.TestCase):
    def test_temporal_coupling(self):
        seed = np.zeros((11, 2))
        target = seed.copy()
        target[5, 0] = 1.0

        def residual(x):
            return x - target

        fitted, value = trajectory(seed, residual, [3.0, 3.0])
        self.assertLess(value, 1)
        self.assertGreater(fitted[4, 0], 0.05)
        np.testing.assert_allclose(fitted[:, 1], 0, atol=1e-8)
        np.testing.assert_allclose(fitted, fitted[::-1], atol=1e-7)

    def test_support(self):
        options = list(plans(0.38))
        self.assertEqual({p[1] for p in options}, {-1, 0, 1})
        self.assertTrue(any(p[3] > 0 for p in options))
        self.assertIn(("plant", 0, 0, 0), options)

    def test_ambiguous_task(self):
        for opts in [
            {},
            dict(point=[1, 0, 1], ceiling=2),
            dict(point=[0, 0, 1], axis=[0, 0, 0]),
        ]:
            with self.assertRaises(ValueError):
                solve(None, None, **opts)
