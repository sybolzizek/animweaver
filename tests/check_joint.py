"""Regression for joint weighted projection and local safety constraints."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators"))
from surface_edit import solve_joint
from surface_edit.projection import landmark_offsets

p = np.array([(x, y, 0.0) for y in range(5) for x in range(7)])
f = np.array(
    [t for i in range(28) if i % 7 != 6 for t in [(i, i + 1, i + 8), (i, i + 8, i + 7)]]
)
front = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
side = [[0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]


class JointTest(unittest.TestCase):
    def test_landmark_offsets(self):
        d = landmark_offsets(
            p[:2],
            [(front, [[1, 2], [1, 1]], 1), (side, [[3, 4], [np.nan, np.nan]], [1, 0])],
        )
        np.testing.assert_allclose(d, [[1, 3, 3], [1, 1, 0]])

    def test_bad_landmark_weight(self):
        with self.assertRaises(ValueError):
            landmark_offsets(p[:1], [(front, [[0, 0]], -1)])

    def test_sliding_contact(self):
        r = solve_joint(
            p,
            f,
            region=[17],
            rigidity=0,
            spheres=[([17], [3, 2, -2], 2.1, 1000)],
            views=[dict(camera=front, curve=([17], [[1, 2.1], [5, 2.1]]), weight=1000)],
        )
        x, y, z = r["positions"][17]
        self.assertAlmostEqual(x, 3, places=4)
        self.assertAlmostEqual(y, 2.1, places=2)
        self.assertAlmostEqual(np.hypot(y - 2, z + 2), 2.1, places=2)

    def test_invalid_contact(self):
        with self.assertRaises(ValueError):
            solve_joint(p, f, spheres=[([17], p[17], 1, 1)])
        with self.assertRaises(ValueError):
            solve_joint(
                p, f, views=[dict(camera=front, curve=([17], [[0, 1], [0, 1]]))]
            )

    def test_evaluated_guard(self):
        r = solve_joint(
            p,
            f,
            region=[17],
            points=[([17], [[3, 2, 0.2]], 1000)],
            surface_guard=lambda q: q[17, 2] <= 0.075,
        )
        self.assertGreater(r["report"]["surface_rejections"], 0)
        self.assertGreater(r["positions"][17, 2], 0)
        self.assertLessEqual(r["positions"][17, 2], 0.075)

    def test_views(self):
        r = solve_joint(
            np.asfortranarray(p),
            f,
            points=[([17], [[3.05, 2, 0.1]], 20)],
            views=[
                dict(camera=front, landmarks=([17], [[3.1, 2.05]]), weight=1000),
                dict(camera=side, landmarks=([17], [[0.18, 2.05]]), weight=1000),
            ],
            pins=[0, 6, 28, 34],
        )
        np.testing.assert_allclose(r["positions"][17], [3.1, 2.05, 0.18], atol=0.004)
        np.testing.assert_array_equal(r["positions"][[0, 6, 28, 34]], p[[0, 6, 28, 34]])
        self.assertTrue((np.diff(r["report"]["loss"]) < 0).all())

    def test_adaptive(self):
        r = solve_joint(
            p,
            f,
            region=[15, 19],
            points=[([15, 19], [[1, 2, 5], [5, 2, 0.15]], 1e5)],
            bounds=dict(stretch_bounds=(0.7, 1.25)),
            iterations=3,
        )
        self.assertEqual(r["report"]["limited_vertices"], [15])
        self.assertAlmostEqual(r["positions"][19, 2], 0.15, places=4)
        self.assertTrue(0.1 < r["positions"][15, 2] < 0.76)
        self.assertLessEqual(r["quality"]["stretch_max"], 1.25)

    def test_weighted(self):
        r = solve_joint(
            p,
            f,
            points=[([17], [[3, 2, 0.4]], 3), ([17], [[3, 2, 0]], 1)],
            region=[17],
            rigidity=0,
            bending=0,
        )
        self.assertAlmostEqual(r["positions"][17, 2], 0.3, places=5)

    def test_thickness(self):
        r = solve_joint(
            p,
            f,
            points=[([17], [[3.5, 2, 0]], 1e4)],
            region=[17],
            bounds=dict(thickness_pairs=[[17, 18]], min_thickness_ratio=0.9),
            iterations=4,
        )
        self.assertGreaterEqual(r["quality"]["signed_thickness_ratio_min"], 0.9)
        self.assertIn(17, r["report"]["limited_vertices"])

    def test_outline(self):
        r = solve_joint(
            p, f, views=[dict(camera=front, outline=p[[0, 6, 34, 28], :2] + [0.1, 0.2])]
        )
        self.assertLess(r["report"]["final_rms"]["outline0"], 0.01)

    def test_depth(self):
        cam = [[3, 0, 0, 0], [0, 3, 0, 0], [0, 0, 1, 3]]
        r = solve_joint(p, f, views=[dict(camera=cam, landmarks=([17], [[3.1, 2.1]]))])
        self.assertLess(r["report"]["final_rms"]["pixels0"], 0.01)
        with self.assertRaises(ValueError):
            solve_joint(
                p, f, views=[dict(camera=-np.array(cam), landmarks=([17], [[3, 2]]))]
            )


if __name__ == "__main__":
    unittest.main()
