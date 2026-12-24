import unittest
import numpy as np
from operators.asset_adaptive import split, decompose
from operators.asset_surface import observe_depth, reconstruct


class Adaptive(unittest.TestCase):
    def test_conforming(self):
        p = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
        f = np.array([[0, 1, 2], [2, 1, 3]])
        edges = np.array([[0, 1], [1, 2], [0, 2], [1, 3], [2, 3]])
        for mask in range(32):
            ids = np.flatnonzero(mask & (1 << np.arange(5)))
            q, t = split(p, f, edges, ids)
            a, b, c = q[t].transpose(1, 0, 2)
            area = np.cross(b - a, c - a)[:, 2]
            self.assertTrue(np.all(area > 0))
            self.assertAlmostEqual(area.sum(), 2)
            self.assertEqual(len(t), 2 + len(ids) + int(1 in ids))

    def test_reconstruct(self):
        K = np.array([[100, 0, 32], [0, 100, 32], [0, 0, 1]])
        views = {}
        images = {}
        y, x = np.indices((65, 65))
        for i in range(2):
            T = np.eye(4)
            T[0, 3] = -i * 0.06
            views[i] = observe_depth(K, T, np.ones_like(x, float))
            images[i] = 0.5 + 0.2 * np.sin((x + 6 * i) * 0.25)
        color, light = decompose(views[0], images[0])
        np.testing.assert_allclose(color[..., 0] * light ** (1 / 2.2), images[0])
        result = reconstruct(
            views, images, voxel=0.025, radius=0.05, limit=0.025, budget=12
        )
        self.assertLessEqual(sum(t["added"] for t in result["history"]), 12)
        self.assertTrue(np.isfinite(result["positions"]).all())
