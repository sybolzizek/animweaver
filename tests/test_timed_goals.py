import unittest
import numpy as np
from operators.timed_goals import (
    Goal,
    RigidTrack,
    coupled,
    contacts,
    solve_tracks,
    explain,
    wrap_tracks,
)


class TimedGoals(unittest.TestCase):
    def setUp(self):
        self.t = np.linspace(0, 1, 13)
        self.q = np.zeros((13, 3))
        self.fk = lambda x: dict(hand=x)

    def test_join(self):
        a = np.zeros((13, 6))
        a[:, 0] = 0.21
        objs = {
            "a": RigidTrack(a, {"p": [0, 0, 0]}),
            "b": RigidTrack(a * 2, {"p": [-0.15, 0, 0]}),
            "wall": RigidTrack(a * 3, {"p": [0, 0, 0]}, False),
        }
        gs = [
            Goal("hand", 0.25, 0.75, [0, 0, 0], relative="a.p"),
            Goal("b.p", 0.25, 0.75, [0, 0, 0], relative="a.p"),
            Goal("hand", 0, 1, 0.3, "clearance", "wall.p"),
        ]
        q, objects, report = coupled(self.q, self.fk, self.t, gs, [0.15] * 3, objs)
        self.assertTrue(all(x["met"] for x in report))
        self.assertGreater(q[6, 0], 0.08)
        self.assertLess(objects["a"][6, 0], 0.21)
        np.testing.assert_array_equal(objects["wall"], a * 3)

    def test_velocity(self):
        goals = [Goal("hand", 0.25, 0.75, [0.15, 0, 0], "velocity")]
        q = solve_tracks(self.q, self.fk, self.t, goals, [0.1] * 3)
        self.assertTrue(explain(self.fk(q), self.t, goals)[0]["met"])

    def test_failure(self):
        g = Goal("hand", 0.5, 0.5, [3, 0, 0])
        q = solve_tracks(self.q, self.fk, self.t, [g], [0.1] * 3)
        r = explain(self.fk(q), self.t, [g])[0]
        self.assertFalse(r["met"])
        self.assertEqual(r["frame"], 7)
        self.assertGreater(r["excess"], 2.7)

    def test_wrap(self):
        windows = [(0, 0, 0.25), (1, 0, 0.75), (0, 0.68, 1)]
        a = contacts(self.t, windows)
        self.assertEqual(a[6, 0], 0)
        self.assertEqual(a[-1, 1], 0)
        with self.assertRaises(ValueError):
            contacts(self.t, [(1, 0, 0.2)])
        path, offsets = wrap_tracks(self.t, np.linspace(0, -np.pi, 13), windows)
        self.assertGreater(path[6, 1], 0)
        self.assertEqual(offsets.shape, (13, 2))

    def test_direction(self):
        q = self.q.copy()
        q[:, 1] = 1
        r = explain(self.fk(q), self.t, [Goal("hand", 0, 1, q * 3, "direction")])
        self.assertTrue(r[0]["met"])
