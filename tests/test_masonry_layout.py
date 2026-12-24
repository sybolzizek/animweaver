"""Metric return and watertight profile tests, independent of scenes and Blender."""

import unittest
import numpy as np
from operators import masonry_layout as layout


class TestReturn(unittest.TestCase):
    def make(self, runs=((8, 5), (2, 5), (8, 12)), wall=8.1, **changes):
        options = dict(seat=1.0, ring=0.31, plinth=0.84, repeat=0.53, edge=0.04)
        return layout.spans(runs, wall, **(options | changes))

    def test_end_wall_limits_both_rails_and_masonry(self):
        result = self.make()
        self.assertEqual([(a.start, a.end) for a in result], [(2, 5), (5, 8)])
        for s in result:
            np.testing.assert_allclose(s.grid[[0, -1]], [s.start + 0.42, s.end - 0.42])
            np.testing.assert_allclose(np.diff(s.grid), 0.54)
            for foot, y in zip(s.seat_edges, [s.start, s.end]):
                self.assertAlmostEqual(
                    layout.bearing_fraction(foot, (y - 0.5, y + 0.5)), 1.0
                )
        self.assertLess(result[0].seat_edges[1][1], result[1].seat_edges[0][0])

    def test_reject_unseated_or_overlapping_returns(self):
        for kwargs in [
            dict(wall=6.7),
            dict(wall=2.0),
            dict(runs=[[2, 4.9], [5, 8]]),
            dict(runs=[[2, 5.12], [5, 8]]),
            dict(plinth=3.1),
            dict(repeat=0),
            dict(ring=0.48),
            dict(edge=-0.1),
            dict(wall=float("nan")),
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.make(**kwargs)
        self.assertAlmostEqual(layout.bearing_fraction((1, 3), (2, 5)), 0.5)

    def test_recover_joint_without_artificial_split(self):
        a, b = self.make(runs=((2, 5.00004), (5, 8)))
        self.assertEqual(a.end, b.start)
        self.assertAlmostEqual(a.end, 5.00002)
        s = self.make(wall=12)[-1]
        self.assertAlmostEqual(s.radius, 1.54)
        self.assertEqual(s.panels, 6)

    def test_wedges_and_infill_use_same_extrados(self):
        s = self.make()[0]
        ring = layout.reveal(s, depth=0.6, lip=0.03)
        wall = layout.spandrel(s, 2.0, subdivisions=32)
        np.testing.assert_allclose(
            np.linalg.norm(wall[1:-3], axis=1), np.max(ring[:, 0])
        )
        self.assertAlmostEqual(ring[:, 0].min(), s.radius)
        self.assertAlmostEqual(np.ptp(wall[:, 0]), s.end - s.start)
        self.assertTrue(np.all(np.diff(wall[:-2, 0]) > 0))
        with self.assertRaises(ValueError):
            layout.spandrel(s, s.radius + s.ring)
        with self.assertRaises(ValueError):
            layout.reveal(s, depth=0.1, lip=0.06)

    def test_bond_fills_each_course_and_staggers_joints(self):
        rows = {}
        for a, b, low, high in layout.courses(-1, 3, 0.5, 2.0, pitch=0.9, rise=0.3):
            rows.setdefault((low, high), []).append((a, b))
        self.assertEqual(len(rows), 5)
        last = None
        for blocks in rows.values():
            edges = np.array(blocks)
            np.testing.assert_allclose(edges[:-1, 1], edges[1:, 0])
            self.assertEqual((edges[0, 0], edges[-1, 1]), (-1.0, 3.0))
            self.assertGreaterEqual(np.diff(edges, axis=1).min(), 0.5)
            if last is not None:
                self.assertNotEqual(last, blocks)
            last = blocks


class TestElevation(unittest.TestCase):
    def setUp(self):
        v, u = np.mgrid[0:1:12j, 0:1:21j]
        self.uv = np.c_[u.ravel(), v.ravel()]
        self.depth = (0.07 + 0.06 * np.cos(3 * np.pi * u) ** 2 + 0.04 * v).ravel()

    def test_closed_seams_and_uv_islands(self):
        s = layout.relief_post(self.uv, self.depth, 0.82, 2.9, samples=16, levels=13)
        p, f, uv = (s[k] for k in ("p", "f", "uv"))
        self.assertEqual(uv.shape, (*f.shape, 2))
        self.assertTrue(np.all((uv >= 0) & (uv <= 1)))
        # Each edge is incident to two opposite half-edges, including both caps.
        edges = np.c_[f.ravel(), np.roll(f, -1, axis=1).ravel()]
        unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        self.assertTrue(np.all(counts == 2))
        self.assertEqual(len(p) - len(unique) + len(f), 2)
        self.assertEqual(len(np.unique(edges, axis=0)), len(edges))
        a, b, c = p[f].transpose(1, 0, 2)
        self.assertGreater(np.linalg.norm(np.cross(b - a, c - a), axis=1).min(), 1.0e-8)
        self.assertGreater(float(np.sum(a * np.cross(b, c))), 0.0)
        np.testing.assert_allclose(np.ptp(p, axis=0)[2], 2.9)
        self.assertEqual(len(np.unique(uv[f == 0], axis=0)), 3)
        np.testing.assert_allclose(s["envelope"][:, 1], -p[8 : 13 * 64 : 64, 1])

    def test_flat_and_bad_measurements(self):
        s = layout.relief_post(
            self.uv, np.zeros_like(self.depth), 1.0, 3.0, samples=10, levels=8
        )
        np.testing.assert_allclose(s["envelope"][:, 1:], 0.5)
        with self.assertRaises(ValueError):
            layout.relief_post(self.uv * 0.96, self.depth, 1.0, 3.0)
        with self.assertRaises(ValueError):
            layout.relief_post(self.uv, self.depth, 0.3, 3.0)


if __name__ == "__main__":
    unittest.main()
