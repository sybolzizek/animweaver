import unittest
import numpy as np
from operators.timed_goals import motion_event, explain


class EventTests(unittest.TestCase):
    def test_transition(self):
        goals = motion_event(
            "hand",
            0.5,
            [0, 0, 0],
            incoming=[1, 0, 0],
            outgoing=[-1, 0, 0],
            relative="ball",
        )
        t = np.arange(25) / 24
        tracks = {"ball": np.tile([2.0, 0, 0], (25, 1))}
        tracks["hand"] = tracks["ball"] - np.abs(t - 0.5)[:, None] * [1, 0, 0]
        self.assertTrue(all(r["met"] for r in explain(tracks, t, goals)))
        self.assertEqual([r["frame"] for r in explain(tracks, t, goals)], [13, 12, 14])

    def test_rate(self):
        with self.assertRaises(ValueError):
            motion_event("a", 0, [0, 0, 0], fps=0)

    def test_stop_vs_pass(self):
        t = np.arange(25) / 24
        v = np.outer(t, [6, 0, 0])
        for speed in (0, 6):
            g = motion_event("tip", 0.5, [3, 0, 0], velocity=[speed, 0, 0])
            self.assertEqual(explain({"tip": v}, t, g)[1]["met"], speed == 6)
