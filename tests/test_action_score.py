import unittest
import numpy as np
from operators.action_score import Via, Strike, allocate, route, shared_grip_intervals


class ScoreTests(unittest.TestCase):
    def test_budget(self):
        t = allocate([(0.1, 1), (0.2, 3)], 2)
        self.assertEqual(t[-1], 2)
        self.assertTrue(np.allclose(t * 24, np.round(t * 24)))
        self.assertGreater(t[2] - t[1], t[1])
        with self.assertRaises(ValueError):
            allocate([(0.5, 1)], 0.3)

    def test_mirror(self):
        for sign, left, right in [(1, "L", "R"), (-1, "R", "L")]:
            plan = route(
                [Via("behind", left), Via("front", right), Strike((0.3, -1, 1), 120)],
                0.5,
                1.86,
                2.4,
            )
            self.assertAlmostEqual(plan[3][3], sign * 2 * np.pi)
            self.assertEqual(sum(x[0] == "release" for x in plan), 1)

    def test_sequence(self):
        with self.assertRaises(ValueError):
            route([Via("front", "R")], 0.5, 1, 2)
        with self.assertRaises(ValueError):
            route([Via("behind", "L"), Strike((0, -1, 1), 90)], 0.5, 1, 2)

    def test_windows(self):
        self.assertEqual(
            shared_grip_intervals(
                {
                    "close.L": np.array([1, 0, 1, 1, 1]),
                    "close.R": np.array([1, 1, 1, 1, 0]),
                }
            ),
            [(0, 0), (2, 3)],
        )
