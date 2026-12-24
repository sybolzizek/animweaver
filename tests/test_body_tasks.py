import unittest
import numpy as np
from operators.body_tasks import step_targets, origins, turn, local_keys


class BodyTaskTests(unittest.TestCase):
    def test_swing_only(self):
        t = np.linspace(0, 2, 49)
        ankles = [[0.16, 0, 0.07], [-0.16, 0, 0.07]]
        R, p, h = step_targets(t, ankles, [(0, 0.2, 0.8, 1), (1, 1.1, 1.6, 1)])
        fixed = (h[1:] == 0) & (h[:-1] == 0)
        np.testing.assert_allclose(np.diff(p, axis=0)[fixed], 0)
        np.testing.assert_allclose(np.diff(R, axis=0)[fixed], 0)
        self.assertFalse((h > 0).all(1).any())
        with self.assertRaises(ValueError):
            step_targets(t, ankles, [(0, 0.1, 0.7, 1), (1, 0.5, 0.8, 1)])

    def test_intermediate_unmapped_bones(self):
        a = np.zeros(3)
        b = {
            "root": (None, a, a),
            "parent": ("root", a, a),
            "tip": ("parent", np.array([1.0, 0, 0]), a),
        }
        R = turn(np.linspace(0, np.pi / 2, 4))
        rot = {"root": R, "tip": R}
        positions = origins(b, rot, np.zeros((4, 3)))
        np.testing.assert_allclose(positions["tip"][-1], [0, 1, 0], atol=1e-7)
        np.testing.assert_allclose(local_keys(b, rot)["tip"][:, 0], 1)

    def test_rail_fit_accounts_for_approach(self):
        from operators.body_tasks import rail_fit

        points = np.array([[0.13, 0, 0.085, 1], [0.17, 0, 0, 2], [-0.17, 0, 0, 2]])
        g = rail_fit(points, (2, 2), 0.165)
        self.assertLess(g["half"], 0.13)
        self.assertGreater(g["grip_gap"], 0)
        self.assertLess(g["grip_gap"], 0.002)
        with self.assertRaises(ValueError):
            rail_fit(points, (3, 4), 0.165)
