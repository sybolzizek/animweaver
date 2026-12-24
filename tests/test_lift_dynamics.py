from importlib.util import find_spec
import unittest
import numpy as np
from operators.lift_dynamics import simulate


@unittest.skipUnless(find_spec("mujoco"), "optional MuJoCo")
class LiftTest(unittest.TestCase):
    def trial(self, mass, limit):
        t = np.arange(216) / 24
        p = np.tile([0.0, -0.55, 0.68], (len(t), 1))
        p[:, 2] += 0.22 * np.clip(np.minimum(t - 4.3, 7.8 - t), 0, 1)
        s = np.tile([[0.15, -0.18, 1.0], [-0.15, -0.18, 1.0]], (len(t), 1, 1))
        return simulate(p, np.zeros_like(t), s, mass, limit=limit)

    def test_lift(self):
        r = self.trial(8, 60)
        self.assertAlmostEqual(r["crate"][90, 2], 0.68, delta=0.001)
        self.assertGreater(r["crate"][145, 2], 0.85)
        self.assertAlmostEqual(r["load"][145, :, 2].sum(), 78.48, delta=1)
        self.assertAlmostEqual(r["crate"][-1, 2], 0.68, delta=0.001)

    def test_unliftable(self):
        self.assertLess(self.trial(25, 10)["crate"][:, 2].max(), 0.685)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self.trial(0, 40)
