import unittest
import numpy as np
from operators.asset_whole import radial_skin, bed_sector, register, sector_exposure
from operators.reference_volume import View


class Whole(unittest.TestCase):
    def test_seating(self):
        a = np.linspace(-1, 1, 25)
        z = np.linspace(0, 1, 11)
        t, v = np.meshgrid(a, z)
        p = np.c_[np.sin(t.ravel()), np.cos(t.ravel()), v.ravel()]
        points, f = radial_skin(p, [0, 0, 0], z, a, symmetry=True)
        self.assertEqual(len(f), 240)
        grid = points.reshape(len(z), len(a), 3)
        x = np.array([[0.0, 0.8, 0.5], [0.0, 1.3, 0.5], [0.0, 2.0, 2.0]])
        stats = sector_exposure({"part": x}, grid, np.zeros(3))
        self.assertEqual(stats["part"]["buried_fraction"], 0.5)
        self.assertTrue(
            np.allclose(bed_sector(x, grid, np.zeros(3), 0.1)[:, 1], [0.8, 0.9, 2])
        )

    def test_missing_edges(self):
        mask = np.zeros((64, 64), bool)
        mask[10:54, 10:54] = True
        v = View(mask, [[10, 0, 0, 32], [0, 10, 0, 32]])
        p = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        m, r = register(
            {"a": p, "b": p + 0.01, "c": p + 0.02},
            [v],
            [np.zeros((64, 64, 3), "uint8")],
            groups={"b": "a"},
        )
        self.assertEqual(r["parameters"], 12)
        self.assertEqual(len(r["contacts"]), 1)
        self.assertTrue(np.allclose(m["a"], np.eye(4)))
