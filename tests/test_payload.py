import unittest
import numpy as np
from operators.payload import supported_load


class LoadTest(unittest.TestCase):
    def test_steady_load_and_release(self):
        p = np.zeros((120, 3))
        p[10:90, 2] = 0.3
        g = np.ones(120)
        g[90:] = 0
        x, f = supported_load(p, 8, 24, g)
        self.assertAlmostEqual(f[80, 2], 78.48, places=4)
        self.assertAlmostEqual(x[80, 2], 0.3 - 78.48 / 3900, places=5)
        self.assertGreaterEqual(x[:, 2].min(), 0.0)
        self.assertEqual(x[-1, 2], 0.0)
        self.assertEqual(f[-1, 2], 0.0)
        a, b = supported_load(p, 0, 24, g)
        np.testing.assert_array_equal(a, p)
        self.assertFalse(b.any())

    def test_no_ground_in_gap(self):
        with self.assertRaises(ValueError):
            supported_load(
                np.array([[0.0, 0, 0], [0.5, 0, 0], [1.0, 0, 0]]), 8, 24, np.zeros(3)
            )
