import unittest
import numpy as np
from operators.asset_construct import section_fit, routes, recess, branches
from operators.reference_volume import View
from operators.asset_parts import fit


class Construct(unittest.TestCase):
    def test_radial(self):
        y, x = np.indices((128, 128))
        v = View(
            (x - 64) ** 2 + (y - 64) ** 2 < 46**2, [[100, 0, 0, 64], [0, -100, 0, 64]]
        )
        p, f, _ = fit(v, np.zeros_like(x), v.mask, thickness=0.08)
        spec = section_fit(p, f, v)
        self.assertAlmostEqual(spec["radius"], 0.46, delta=0.015)
        self.assertAlmostEqual(spec["depth"], 0.08, places=5)
        with self.assertRaises(ValueError):
            section_fit(p, f, v, 2)

    def test_hex(self):
        y, x = np.indices((128, 128))
        v = View(
            (x - 64) ** 2 + (y - 64) ** 2 < 50**2, [[100, 0, 0, 64], [0, -100, 0, 64]]
        )
        t = np.arange(6) * np.pi / 3 + 0.3
        p = np.vstack(
            [np.c_[np.cos(t), np.sin(t), np.ones(6)], np.array([[0.0, 0.0, 1.0]])]
        )
        p = np.vstack([p, p - [0, 0, 0.2]])
        f = np.c_[np.arange(6), (np.arange(6) + 1) % 6, np.full(6, 6)]
        spec = section_fit(p, f, v, 6)
        self.assertAlmostEqual(spec["radius"], 1, places=5)
        self.assertLess(spec["rms"], 1e-6)

    def test_tube(self):
        x = np.linspace(-1, 1, 50)
        p = np.c_[x, x * 0, x * 0]
        hull = (p, np.arange(48).reshape(-1, 3), np.ones(16))
        lines = routes([(p, np.full(len(p), 0.08))], hull, 1)
        self.assertEqual(len(lines), 1)
        self.assertLess(recess(np.array([[0.0, 0.08, 0]]), lines)[0, 1], 0.08)
        with self.assertRaises(ValueError):
            branches([], 1)
