"""Regression checks for a sewn, open jacket. No character assets are needed."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators import set_in_fit as fit  # noqa: E402


class JacketTest(unittest.TestCase):
    def test_sleeves_do_not_inflate_bust(self):
        # Cut three disjoint square tubes, including the two small sleeves.
        xy = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        faces = np.array(
            [[i, j, j + 4] for i, j in zip(range(4), [1, 2, 3, 0])]
            + [[i, j + 4, i + 4] for i, j in zip(range(4), [1, 2, 3, 0])]
        )
        blocks = []
        for x, width in ((0, 1), (-2, 0.4), (2, 0.4)):
            blocks.append(
                np.c_[np.tile(xy, (2, 1)) * width + [x, 0], np.repeat([0, 1], 4)]
            )
        p = np.concatenate(blocks)
        f = np.concatenate([faces + i for i in (0, 8, 16)])
        rings = fit.plane_loops(p, f, 0.25)
        self.assertEqual(len(rings), 3)
        self.assertAlmostEqual(np.ptp(rings[0][:, 0]), 2)
        self.assertFalse(fit.plane_loops(p, f, 2))

    def test_field_mirrors_and_keeps_outside_points(self):
        v = np.array([[0.25, 0.2, 0.5], [-0.25, 0.2, 0.5], [0, 0.2, 0.5], [2, 2, 2]])
        field = np.indices((2, 2, 2)).transpose(1, 2, 3, 0) * 0.1
        out = fit.apply(v, field, np.zeros(3), 1)
        np.testing.assert_allclose(out[:3], v[:3] * 1.1)
        np.testing.assert_array_equal(out[3], v[3])
        with self.assertRaises(ValueError):
            fit.apply(v, field, np.zeros(3), 0)

    def test_widen_on_fitted_shoulders_only(self):
        front = np.arange(12).reshape(6, 2)
        back = front + 12
        back[-1] = front[-1]
        sleeve = front[1:, -1][None, :]
        panels = front, back, sleeve, sleeve
        p = np.array(
            [
                [x, y, z * 0.05]
                for y in (-0.05, 0.05)
                for z in range(6)
                for x in (0.08, 0.20)
            ]
        )
        # Include the opposite seam tip and a sample on each sleeve cap.
        p = np.vstack([p, [-0.2, -0.05, 0.25], [0.24, 0, 0.22], [-0.24, 0, 0.22]])
        grid = np.zeros((30, 16, 30, 3), dtype="f")
        grid[..., 0] = 0.005
        field = dict(grid=grid, origin=np.array([0, -0.08, 0]), step=0.01)
        before = fit.apply(p, **field)
        wide = fit.widen_shoulders(field, p, panels, yoke=3, extra_width=0.02)
        delta = fit.apply(p, **wide) - before
        np.testing.assert_array_equal(fit.apply(p, **field), before)
        np.testing.assert_allclose(delta[[11, -3, -2, -1], 0], [0.01, -0.01] * 2)
        np.testing.assert_array_equal(delta[:, 1:], 0)
        np.testing.assert_array_equal(delta[front[:4]], 0)
        np.testing.assert_array_equal(delta[front[:, 0]], 0)
        for invalid in (-0.02, float("nan"), 0.3):
            with self.assertRaises(ValueError):
                fit.widen_shoulders(field, p, panels, yoke=3, extra_width=invalid)

    def test_opening_is_not_fabric(self):
        # Parallel front/back strips, sewn at the top and armhole.
        front = np.arange(12).reshape(6, 2)
        back = front + 12
        back[-1] = front[-1]
        sleeve = front[1:, -1][None, :]
        p = np.array(
            [[x, y, z] for y in (-0.1, 0.1) for z in range(6) for x in (0.05, 0.2)]
        )
        m = fit.measure(
            p, (front, back, sleeve, sleeve), dict(axilla=2, bust=2, body=0.8), 3
        )
        self.assertAlmostEqual(m["opening"], 0.10)
        self.assertAlmostEqual(m["panel_arc"], 0.6)
        self.assertAlmostEqual(m["envelope"], 1.2)
        self.assertAlmostEqual(m["depth"], 0.2)


if __name__ == "__main__":
    unittest.main()
