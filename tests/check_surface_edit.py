"""Regression for optional surface kit. No assets, renders or network required."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators"))
from surface_edit import (
    edit,
    edge_distance,
    partition_faces,
    inspect_surface,
    split_residual,
)

p = np.array([(x, y, 0.0) for y in range(5) for x in range(5)])
f = np.array(
    [t for i in range(20) if i % 5 != 4 for t in [(i, i + 1, i + 6), (i, i + 6, i + 5)]]
)


class SurfaceTest(unittest.TestCase):
    def test_islands(self):
        v = np.vstack((p, p + [0, 0, 0.0001]))
        faces = np.vstack((f, f + 25))
        d = edge_distance(v, faces, [12])
        self.assertAlmostEqual(d[13], 1)
        self.assertTrue(np.isinf(d[25:]).all())
        for method in ["arap", "biharmonic"]:
            kw = dict(method=method, pins=[13], radius=1.7)
            r = edit(v, faces, [12], [[2, 2, 0.18]], **kw)
            np.testing.assert_allclose(r["positions"][12], [2, 2, 0.18])
            frozen = np.setdiff1d(np.arange(len(v)), r["active"])
            np.testing.assert_array_equal(r["positions"][frozen], v[frozen])
            np.testing.assert_array_equal(
                r["positions"], edit(v, faces, [12], [[2, 2, 0.18]], **kw)["positions"]
            )

    def test_seam(self):
        labels = np.array(
            partition_faces(f, barrier_edges=[(j, j + 5) for j in range(2, 22, 5)])[
                "face_regions"
            ]
        )
        self.assertEqual(len(set(labels)), 2)
        ids = np.flatnonzero(labels == labels[0])
        for method in ["arap", "biharmonic"]:
            r = edit(p, f, [11], [[1, 2, 0.15]], face_ids=ids, method=method)
            np.testing.assert_array_equal(r["positions"][p[:, 0] >= 2], p[p[:, 0] >= 2])
            with self.assertRaises(ValueError):
                edit(p, f, [12], [[2, 2, 0.1]], face_ids=ids, method=method)

    def test_bounds(self):
        q = p.copy()
        q[12] = [0, 0, 0]
        self.assertTrue(inspect_surface(p, q, f, strict=False)["bad_triangles"])
        with self.assertRaises(ValueError):
            inspect_surface(p, q, f)
        with self.assertRaises(ValueError):
            edit(p, f, [12], [[20, 20, 0]], radius=0.5, method="biharmonic")
        with self.assertRaises(ValueError):
            edit(p, f, [12], [[20, 20, 0]], radius=0.5)

    def test_stretch(self):
        rot = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        self.assertTrue(
            inspect_surface(p, p @ rot, f, stretch_bounds=(0.999, 1.001))[
                "within_bounds"
            ]
        )
        q = p * [1.5, 2 / 3, 1.0]
        r = inspect_surface(p, q, f, stretch_bounds=(0.8, 1.3), strict=False)
        self.assertAlmostEqual(r["area_ratio_min"], 1.0)
        self.assertAlmostEqual(r["stretch_max"], 1.5)
        self.assertEqual(len(r["bad_stretch_ids"]), len(f))
        with self.assertRaises(ValueError):
            inspect_surface(p, q, f, stretch_bounds=(0.8, 1.3))

    def test_bands(self):
        signal = np.sin(p)
        r = split_residual(p, f, signal, scale=1.0)
        np.testing.assert_allclose(r["coarse"] + r["fine"], signal, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
