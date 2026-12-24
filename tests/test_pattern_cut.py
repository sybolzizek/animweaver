import unittest
import numpy as np
from operators.pattern_cut import (
    section,
    matched_edges,
    fit_boundary,
    bridge_rows,
    panel_grid,
    relax_sewn,
    transfer_uv,
)
from operators.sewn_motion import weld_cache
from operators.shell_contact import shell_clearance
from operators.tailoring import Pattern


def length(x):
    return np.linalg.norm(np.diff(x, axis=0), axis=1).sum()


class TestCut(unittest.TestCase):
    def test_measure(self):
        a = [[-1, -2, 0], [0, 0, 0], [2, 3, 0.01], [3, 0, 1], [9, 1, 0]]
        np.testing.assert_array_equal(
            section(a, 0, 0.02, xlim=(-2, 3)), [[-1, -2], [2, 3]]
        )
        with self.assertRaises(ValueError):
            section(a, 4, 0.01)

    def test_register(self):
        x, y, e = matched_edges(
            [[0, 0], [0.14, 0], [1, 0]], [[0, 0], [0, 1.2]], 11, notches=[(0.4, 0.5)]
        )
        self.assertEqual(x.shape, y.shape)
        k = np.argmin(np.abs(x[:, 0] - 0.4))
        np.testing.assert_allclose([x[k, 0], y[k, 1]], [0.4, 0.6])
        np.testing.assert_allclose(e, [0.2, 0], atol=1e-12)
        with self.assertRaises(ValueError):
            matched_edges(x, y, 4, notches=[(0.9, 0.4), (0.1, 0.5)])

    def test_shape(self):
        a = np.array([[0.0, 0], [1, 0]])
        b = np.array([[0.0, 0], [0.5, 0.7], [1, 0]])
        z = fit_boundary(a, b, ease=0.05)
        self.assertAlmostEqual(length(z), 1.05)
        np.testing.assert_allclose(z[[0, -1]], a)
        with self.assertRaises(ValueError):
            fit_boundary(a, b, ease=-0.05)

    def test_short_armhole(self):
        a = np.array([[0, 0], [0.414, 0]])
        b = np.array([[0.0, 0], [0.2415, 0.125], [0.483, 0]])
        with self.assertRaises(ValueError):
            fit_boundary(a, b, ease=0.012)
        z = fit_boundary(a, b, ease=0.012, allow_span_change=True)
        self.assertAlmostEqual(length(z), 0.426)
        np.testing.assert_allclose(z[[0, -1]].mean(0), [0.2415, 0])

    def test_bridge(self):
        g = np.zeros((2, 6, 4, 3))
        g[..., 2] = np.array([0, 0.001, 0.002, 0.15, 0.2, 0.25])[:, None]
        out = bridge_rows(g, g[:, 0] - [0, 0, 0.05], 4)
        np.testing.assert_array_equal(out[:, [0, 4, 5]], g[:, [0, 4, 5]])
        np.testing.assert_allclose(np.diff(out[..., 2], axis=1), 0.05)

    def test_uv_and_relief(self):
        start = np.array([[0, 0], [1, 0], [2, 0.2]])
        end = start + [0, 2]
        flat = panel_grid(
            start,
            end,
            np.linspace(start[0], end[0], 4),
            np.linspace(start[-1], end[-1], 4),
        )
        p = Pattern()
        q = np.dstack([flat, np.zeros(flat.shape[:2])])
        x = p.panel("one", flat, q)
        y = p.panel("two", flat, q + [2, 0, 0])
        p.sew(x[:, -1], y[:, 0])
        core, f, idx = weld_cache(p, p.arrays()[1][None])
        uv = transfer_uv(p)
        np.testing.assert_array_equal(idx[x[:, -1]], idx[y[:, 0]])
        self.assertEqual(uv.shape, (*f.shape, 2))
        out = relax_sewn(core + 0.2, core, f, limit=0.01)
        self.assertLessEqual(np.linalg.norm(out - core, axis=-1).max(), 0.0100001)
        with self.assertRaises(ValueError):
            panel_grid(
                start, end, np.array([start[0], end[0]]), np.array([end[-1], start[-1]])
            )

    def test_sloped_hem(self):
        from operators.shell_contact import circumference_excess

        t = np.arange(48) * np.pi / 24
        ring = np.stack([np.cos(t), np.sin(t), 0.2 * np.cos(t)], -1)
        g = ring[None, :, None] + np.array([[0, 0, 0], [0, 0, 0.1]])
        obstacle = [np.array([[1.2, 0, -0.18]])]
        wrong = shell_clearance(g, obstacle)
        self.assertGreater(circumference_excess(g, wrong)[0, 0], 0.01)
        right = shell_clearance(g, obstacle, local_height=True)
        np.testing.assert_allclose(right, g)
        np.testing.assert_array_equal(circumference_excess(g, wrong, allowance=1), 0)
        high = shell_clearance(g, [np.array([[1.2, 0, 0.2]])], local_height=True)
        self.assertGreater(high[0, 0, 0, 0], 1.2)

    def test_allowance(self):
        t = np.arange(48) * np.pi / 24
        x = np.stack([np.cos(t), np.sin(t), 0 * t], -1)[None, :, None, :] + np.array(
            [[0, 0, 0], [0, 0, 0.1], [0, 0, 0.2]]
        )
        surface = [[[1.05, 0, 0.1]]]
        a = shell_clearance(x, surface, gap=0.01, redistribute=True)
        self.assertGreaterEqual(a[0, 0, 1, 0], 1.06 - 1e-8)

        def perimeter(v):
            return np.linalg.norm(np.roll(v, 1, 1) - v, axis=-1).sum(1)

        np.testing.assert_allclose(perimeter(a), perimeter(x), atol=1e-4)
