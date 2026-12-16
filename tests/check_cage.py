import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators"))
from surface_edit.section_cage import SectionCage


class RingTest(unittest.TestCase):
    def setUp(self):
        self.c = SectionCage(np.arange(5), [0, 0], np.ones((5, 16)))

    def test_slices(self):
        c = self.c
        d = SectionCage.from_mesh(
            c.vertices, c.triangles, [0.5, 2, 3.5], [0, 0], count=16
        )
        np.testing.assert_allclose(np.linalg.norm(d.vertices[:, [0, 2]], axis=1), 1)
        with self.assertRaises(ValueError):
            SectionCage.from_mesh(c.vertices, c.triangles, [1, 2, 5], [0, 0])

    def test_seam(self):
        c = self.c
        v = c.vertices.copy()
        v[:, 2] += v[:, 0] * 0.1
        np.testing.assert_allclose(c.transfer(c.vertices, v), v, atol=1e-7)
        np.testing.assert_array_equal(
            c.transfer(c.vertices, v, mask=np.zeros(len(v))), c.vertices
        )

    def test_independent(self):
        c = self.c
        ids = np.array([32])
        m = np.array([[1.0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        r = c.solve(
            views=[dict(camera=m, directional=(ids, [0, 1], [1.08]), weight=20)],
            region=ids,
        )
        self.assertGreater(r["positions"][32, 2], 1.04)
        self.assertAlmostEqual(r["positions"][32, 0], 0, places=5)
