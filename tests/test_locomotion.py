import unittest
import numpy as np
from operators.locomotion import join
from operators.effort import reaction, inertial_loads
from operators.mocap import anchor


def clip(turn):
    root = np.column_stack([np.zeros(20), -np.arange(20) * 0.05, np.ones(20)]) @ turn.T
    tree = {"Hips": None}
    offset = {"Hips": np.zeros(3)}
    p = {"Hips": root}
    r = {"Hips": np.tile(turn, (20, 1, 1))}
    for s in ("Left", "Right"):
        for i, name in enumerate(("Foot", "ToeBase", "Leg", "ForeArm", "Hand")):
            k = s + name
            tree[k] = "Hips"
            offset[k] = np.array([0.1 if s == "Left" else -0.1, 0, -0.1 * i])
            p[k] = root + turn @ offset[k]
            r[k] = r["Hips"]
    return p, r, tree, offset


class TestLocomotion(unittest.TestCase):
    def test_overlap_keeps_stride_and_lengths(self):
        a = clip(np.eye(3))
        b = clip(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]))
        (p, r, _, _), cut = join(a, b, 7, 0)
        self.assertEqual(len(p["Hips"]), 33)
        self.assertEqual(cut["start"], 13)
        np.testing.assert_allclose(
            np.diff(p["Hips"], axis=0), np.tile([0, -0.05, 0], (32, 1)), atol=1.0e-10
        )
        np.testing.assert_allclose(
            np.linalg.norm(p["LeftFoot"] - p["Hips"], axis=1), 0.1
        )
        np.testing.assert_allclose(np.linalg.det(r["LeftHand"]), 1.0)

    def test_mismatched_bind(self):
        a = clip(np.eye(3))
        b = clip(np.eye(3))
        b[3]["RightFoot"][0] += 0.04
        with self.assertRaises(ValueError):
            join(a, b, 5, 4)

    def test_no_reaction_during_flight(self):
        xyz = np.zeros((12, 1, 3))
        xyz[:, 0, 2] = 1 - 4.905 * (np.arange(12) / 24) ** 2
        _, load, force = inertial_loads(
            xyz, np.array([60]), 24, moving_edges=True, allow_flight=True
        )
        self.assertLess(abs(force[6, 2]), 0.01)
        f, _, res = reaction(xyz[2], load[2], [], [])
        np.testing.assert_array_equal(f, 0)
        np.testing.assert_allclose(res[:3], force[2])

    def test_rolling_pivot(self):
        t = np.linspace(0, 0.7, 12)
        local = np.stack([-0.1 * np.sin(t), 0 * t, -0.1 * np.cos(t)], axis=1)
        path = anchor(np.zeros((12, 3)), local[:, None], np.ones(12, bool))
        np.testing.assert_allclose(
            np.diff((path + local)[:, :2], axis=0), 0, atol=1.0e-10
        )


class TestClearance(unittest.TestCase):
    def test_shoulder_travel_keeps_contact_bounds(self):
        from operators.arm_clearance import smooth_floor

        floor = np.array([0.0, 0.0, 0.1, 0.0, 0.0])
        cap = np.array([0.0, 0.01, 0.1, 0.08, 0.08])
        a = smooth_floor(floor, cap, radius=4)
        self.assertTrue(np.all((floor <= a) & (a <= cap)))
        self.assertGreater(a[3], 0.0)
        self.assertEqual(a[0], 0.0)
        with self.assertRaises(ValueError):
            smooth_floor(floor, cap / 2, radius=2)
