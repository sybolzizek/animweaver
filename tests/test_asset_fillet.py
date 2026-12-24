import unittest
import numpy as np
from operators.asset_fillet import panel, sheet
from operators.asset_parts import fit
from operators.reference_volume import View


class Fillet(unittest.TestCase):
    def test_patch(self):
        y, x = np.indices((96, 96))
        mask = (x - 48) ** 2 + (y - 48) ** 2 < 38**2
        mask &= (x < 63) | (y < 55)
        v = View(mask, [[80, 0, 0, 48], [0, -80, 0, 48]])
        p, f, _ = fit(v, 0.002 * x + 0.03 * np.sin(y / 15), mask, thickness=0.09)
        result, stats = panel(
            p, f, v.pixels(p) / 96, v, thickness=0.09, width=0.03, tol=0.001
        )
        t = result["f"]
        edges = np.sort(np.c_[t.ravel(), np.roll(t, 1, axis=1).ravel()], axis=1)
        self.assertTrue(np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2))
        np.testing.assert_allclose(
            np.linalg.norm(result["normals"], axis=1), 1, atol=1e-6
        )
        self.assertEqual(len(result["material"]), len(t))
        self.assertGreater(stats["stations"], 40)

    def test_gradient(self):
        xy = np.random.default_rng(0).uniform(-1, 1, (400, 2))
        h = sheet(xy, xy[:, 0] ** 2 + xy[:, 1], 0.25)
        delta = np.array([1e-5, 0])
        np.testing.assert_allclose(
            h(xy, 1, 0), (h(xy + delta) - h(xy - delta)) / 2e-5, atol=1e-6
        )
