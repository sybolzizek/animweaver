import unittest
import numpy as np
from operators.asset_layout import layout, locate, pair_windows
from operators.reference_volume import View


class Layout(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((96, 96), bool)
        self.mask[40:56, 32:64] = True
        self.views = [
            View(self.mask, [[10, 0, 0, 48], [0, 0, -10, 48]]),
            View(self.mask, [[0, 10, 0, 48], [0, 0, -10, 48]]),
        ]

    def test_pairs(self):
        a = [("band", [3, 10, 10, 14]), ("band", [5, 40, 20, 42])]
        self.assertEqual(pair_windows(a, a[::-1]), {0: 1, 1: 0})
        with self.assertRaises(ValueError):
            pair_windows(a, a[:1])

    def test_dimensions(self):
        w = [np.array([32, 40, 64, 56]), np.array([40, 40, 56, 56])]
        c, size = locate(self.views, w)
        np.testing.assert_allclose(size, [3.2, 1.6, 1.6])
        np.testing.assert_allclose(c, 0, atol=1e-7)
        with self.assertRaises(ValueError):
            locate(self.views[:1], w[:1])

    def test_shared_fit(self):
        im = np.zeros((96, 96, 3), np.uint8)
        im[self.mask] = 200
        specs = {
            "ring": dict(
                windows={"0": [32, 40, 64, 56], "1": [32, 40, 64, 56]},
                studs=6,
                tilt="ring",
            )
        }
        p, f, r = layout(specs, self.views, [im, im])
        self.assertEqual(len(p), 7)
        self.assertEqual(r["parameters"], 6)
        self.assertEqual(set(p), set(f))
        self.assertTrue(all(np.isfinite(a).all() for a in p.values()))
