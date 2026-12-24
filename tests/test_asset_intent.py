import unittest
import numpy as np
from operators import asset_intent as intent, asset_rgb as rgb


class Intent(unittest.TestCase):
    def test_shell(self):
        y, x = np.mgrid[-4:5, -4:5].reshape(2, -1) / 4
        p = np.c_[x, y, x * x + y * y]
        p[40, 2] = 0.15
        correction = intent.quadratic(
            p, np.arange(len(p)), np.tile([0.0, 0.0, 1.0], (len(p), 1))
        )
        self.assertAlmostEqual(correction[40, 2], -0.15, places=4)

    def test_projection(self):
        y, x = np.indices((96, 96))
        a = np.zeros((96, 96, 3), "uint8")
        a[(x - 48) ** 2 + (y - 48) ** 2 < 32**2] = 176
        images = [a] * 10
        v = rgb.turntable(images)
        p, f = rgb.robust_hull(v, np.ones(3) * 0.49, 32)
        rules = [
            dict(name="body"),
            dict(name="insert", regions=[dict(view=0, box=[0.3, 0.3, 0.7, 0.7])]),
        ]

        def run(other, depth):
            return intent.solve(
                p,
                f,
                v,
                images,
                rules,
                ring=8,
                limit=0.05,
                joints=[("body", other, depth)],
            )

        q, labels, r = run("insert", 0.01)
        self.assertGreater(r["seam_vertices"], 0)
        self.assertEqual(len(set(labels)), 2)
        self.assertGreater(np.linalg.norm(q - run("insert", 0)[0]), 0.001)
        self.assertLessEqual(np.linalg.norm(q - p, axis=1).max(), 0.05001)
        with self.assertRaises(ValueError):
            run("missing", 0.01)
