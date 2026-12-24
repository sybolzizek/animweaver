import unittest
import numpy as np
from operators.asset_trials import recover, feedback, ownership
from operators.reference_volume import View


class Trials(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((64, 64))
        self.v = [
            View(
                abs(x - 32 - 6 * np.sin(y / 9)) < 9, [[20, 0, 0, 32], [0, 0, -20, 32]]
            ),
            View(abs(x - 32) < 8, [[0, 20, 0, 32], [0, 0, -20, 32]]),
        ]

    def test_bend(self):
        p = np.array([[-0.85, -0.6, -1], [0.85, 0.6, 1]])
        variants = recover(p, {"windows": {}}, self.v * 2)
        for name in ["support", "ellipse"]:
            q, f = variants[name]
            self.assertGreater(np.ptp(q.reshape(-1, 12, 3).mean(1)[:, 0]), 0.3)
            self.assertTrue(np.isfinite(q).all())
            self.assertTrue(f)

    def test_tie_keeps_prior(self):
        p = {
            "sheet": np.array(
                [[-0.4, 0, -0.4], [0.4, 0, -0.4], [0.4, 0, 0.4], [-0.4, 0, 0.4]]
            )
        }
        f = {"sheet": [[0, 1, 2, 3]]}
        self.assertEqual(ownership(p, f, self.v[0])[32, 32], 0)
        frames = {i: np.full((64, 64, 3), 120, "uint8") for i in range(2)}
        a, b, c, r = feedback(
            {"prior": (p, f), "same": (p, f)},
            dict(prior=frames, same=frames),
            frames,
            self.v,
            {"sheet": [0.4] * 3},
        )
        self.assertEqual(r["sheet"]["choice"], "prior")
        self.assertEqual(c["sheet"], [0.4] * 3)
