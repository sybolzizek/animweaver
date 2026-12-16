"""Regression tests for offset guide interpolation."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators"))
from portrait_relief import (
    drape,
    surface_flow,
    attach_roots,
    guide_bundle,
    surface_fibers,
    meridian_sheet,
)


class GuideBundleTest(unittest.TestCase):
    def test_knots(self):
        guide = np.array([[0, 0, 0], [0, 2, 1], [2, 3, 4]])
        offsets = np.arange(18).reshape(2, 3, 3)
        paths = guide_bundle(guide, offsets, samples=9)
        np.testing.assert_allclose(paths[:, ::4], guide + offsets)

    def test_linear(self):
        paths = guide_bundle([[0, 0, 0], [2, 4, 6]], np.zeros((1, 2, 3)), samples=3)
        np.testing.assert_allclose(paths[0, 1], [1, 2, 3])

    def test_clearance(self):
        def plane(q):
            q[:, 2] = 0.4
            return q, [0, 0, 1]

        paths = surface_fibers(
            [[0, 0, 0]], [0, 0, 1], [1, 0, 3], [2], 0.1, project=plane
        )
        np.testing.assert_array_equal(paths[0, 0], [0, 0, 0])
        self.assertTrue(np.all(paths[0, 1:, 2] >= 0.4))
        self.assertAlmostEqual(paths[0, -1, 0], 2 * np.cos(0.1))

    def test_parallel(self):
        with self.assertRaises(ValueError):
            surface_fibers([[0, 0, 0]], [1, 0, 0], [1, 0, 0], 1, 0.2)

    def test_profiles(self):
        grid = np.array([[[x, y, 0, 0, 0, 2] for y in range(3)] for x in range(2)])
        result = meridian_sheet(grid, [0.3, 1], [0.2, 2], 0.5)
        np.testing.assert_allclose(result[0, 0], [0.3, 0.2, 0.5])
        np.testing.assert_allclose(result[-1, -1], [1, 2, 0.5])
        with self.assertRaises(ValueError):
            meridian_sheet(grid, [1.1], [0, 1], 0)

    def test_flow_on_cylinder(self):
        def support(q):
            n = q.copy()
            n[:, 2] = 0
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            return n, n

        def field(q, t):
            return np.stack([-q[:, 1], q[:, 0], q[:, 2]], axis=1)

        paths, normals = surface_flow([[2, 0, 0]], field, support, np.pi / 2, steps=64)
        np.testing.assert_allclose(paths[0, -1], [0, 1, 0], atol=0.0001)
        np.testing.assert_allclose(paths, normals)
        snapped = attach_roots(paths * 1.2, support, inset=0.1)
        np.testing.assert_allclose(snapped[0, 0], [0.9, 0, 0])
        np.testing.assert_allclose(snapped[0, -1], paths[0, -1] * 1.2)

    def test_collapsed_flow(self):
        with self.assertRaises(ValueError):
            surface_flow([[1, 0, 0]], lambda q, t: q, lambda q: (q, q), 2)

    def test_drape(self):
        p = np.array([[[0, 0, 0], [1, 0, 0], [2, 0, 0]]] * 2)
        q = drape(p, [1, 2], 10, [0, -1, 0], steps=10, falloff=1)
        np.testing.assert_allclose(q[:, 0], p[[0, 1], [1, 2]])
        np.testing.assert_allclose(q[:, 1] - q[:, 0], [[1, 0, 0]] * 2)
        np.testing.assert_allclose(np.linalg.norm(np.diff(q, axis=1), axis=2), 1)
        self.assertLess(q[0, -1, 1], -8)

    def test_invalid(self):
        for offsets in [np.zeros((0, 2, 3)), np.full((1, 2, 3), np.nan)]:
            with self.assertRaises(ValueError):
                guide_bundle(np.zeros((2, 3)), offsets)


if __name__ == "__main__":
    unittest.main()
