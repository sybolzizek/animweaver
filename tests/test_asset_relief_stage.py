import unittest
import numpy as np
from operators.asset_relief_stage import profile, parallax
from operators.asset_mount import bounds


class Stage(unittest.TestCase):
    def test_meridian(self):
        img = np.zeros((90, 100, 3), "uint8")
        img[20:69, 28:53] = [209, 115, 28]
        fit, mask = profile(img, [10, 12, 80, 79])
        self.assertAlmostEqual(fit["x"], 40, delta=1)
        self.assertAlmostEqual(fit["radius"], 12, delta=1)
        self.assertEqual(fit["height"], 49)
        self.assertTrue(mask[45, 40])
        a = parallax(img, [18, 10, 69, 76], [31, 23, 50, 62])
        self.assertGreater(a[40, 40], 0.95)
        self.assertLess(a[3, 3], 0.01)

    def test_blank(self):
        with self.assertRaises(ValueError):
            profile(np.zeros((35, 35, 3), "uint8"), [0, 0, 30, 30])

    def test_mount(self):
        from types import SimpleNamespace
        from itertools import product

        obj = SimpleNamespace(
            bound_box=list(product([-1.0, 1.0], [0.0, 4.0], [0.0, 2.0]))
        )
        c, d = bounds(obj)
        np.testing.assert_allclose(c, [0, 2, 1])
        np.testing.assert_allclose(d, [2, 4, 2])
        with self.assertRaises(ValueError):
            bounds(SimpleNamespace(bound_box=np.zeros((8, 3))))
