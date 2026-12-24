import unittest
from importlib.util import find_spec
import numpy as np
from scipy.sparse import diags
from operators.asset_rgb import build, partition, turntable, segment, robust_hull


class RGB(unittest.TestCase):
    def test_budget(self):
        a = np.ones(119)
        a[99:] = 0
        g = diags([a, a], [-1, 1]).tocsr()
        labels = partition(g, np.arange(120)[:, None], 6)
        self.assertEqual(len(set(labels[:100])), 6)
        self.assertGreaterEqual(labels.min(), 0)

    def test_hole(self):
        y, x = np.indices((96, 96))
        mask = (x - 48) ** 2 + (y - 48) ** 2 < 32**2
        a = np.zeros((96, 96, 3), "uint8")
        a[mask] = 176
        frames = [a.copy() for _ in range(10)]
        frames[0][40:56, 40:56] = 0
        views = turntable(frames)
        p, f = robust_hull(views, np.ones(3) * 0.49, 32)
        self.assertGreater(np.linalg.norm(p, axis=1).min(), 0.30)
        prior = np.where(mask, 3, 0)
        prior[40:56, 40:56] = 1
        self.assertGreater(segment(a, prior).sum(), 2700)

    @unittest.skipUnless(
        find_spec("pymeshlab") and find_spec("xatlas"), "optional mesh dependencies"
    )
    def test_independent(self):
        y, x = np.indices((128, 128))
        images = []
        parts = {"a": [], "b": []}
        for i in range(8):
            a = np.zeros((128, 128, 3), "uint8")
            for j, name in enumerate(parts):
                mask = (x - 64) ** 2 + (y - 35 - 56 * j) ** 2 < 20**2
                parts[name].append(mask)
                a[mask] = [150, 80 + 95 * j, 47]
            images.append(a)
        out = build(
            images, parts=parts, poles=False, resolution=40, faces=540, size=128
        )
        self.assertGreater(
            out["a"]["positions"][:, 2].min(), out["b"]["positions"][:, 2].max()
        )
        self.assertGreater(out["a"]["coverage"]["fraction"], 0.35)
