import unittest
import numpy as np
from operators.motion_search import expand, shortlist, signature, search


class SearchTests(unittest.TestCase):
    def test_structure(self):
        options = list(
            expand(
                np.array([0, -5.355, 1.38]),
                np.array([0, 4.5, 0]),
                np.array([0, -1.14, 1.02]),
                radius=0.085,
                length=1.86,
                seed=11,
                budget=27,
            )
        )
        self.assertEqual({len(r["times"]) for r, _ in options}, {12, 13})
        self.assertGreater(len({len(r["steps"]) for r, _ in options}), 1)
        for r, _ in options:
            self.assertTrue(np.all(np.diff(r["times"]) > 0))
            self.assertEqual(len(r["times"]), len(r["grip_track"]))

    def test_fallback(self):
        rows = [dict(score=i, group="a") for i in range(4)]
        selected = shortlist(rows, lambda r: r["score"], lambda n: [2 - n, 0.02])
        self.assertEqual(selected["a"]["score"], 2)
        self.assertNotIn("surface", rows[0])

    def test_mirror(self):
        t = np.arange(7.0)
        a = dict(
            contact=4,
            tool=np.column_stack((t, t * 0, t * 0)),
            axis=np.zeros((7, 3)),
            end=1,
            length=2,
            ball=np.zeros((7, 3)),
            mass_points=np.zeros((7, 1, 3)),
        )
        self.assertEqual(signature(a), ("step", "sweep"))
        a["tool"] *= -1
        self.assertEqual(signature(a), ("step", "sweep"))
        a["tool"][:, 2] = 2 * t
        self.assertEqual(signature(a), ("step", "rise"))

    def test_bad_objective(self):
        with self.assertRaises(ValueError):
            search(None, None, None, None, None, expression=[1, 2])
