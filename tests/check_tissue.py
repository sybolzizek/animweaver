import unittest
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators"))
from surface_edit.tissue import contract, section


class TissueTests(unittest.TestCase):
    def test_compression_fold(self):
        from surface_edit.tissue import compression_fold

        path = [[0, 0, 1, 3], [5, 1, 2, 3], [10, 0, 1, 3]]
        points = [[5, -1, 2], [5, 1, 2], [5, 5, 2], [0, 0, 1], [5, 1, 6]]
        delta = compression_fold(points, path, [2, 4], depth=.9,
                                 compression=.15, shoulders=[.3, .6])
        np.testing.assert_allclose(delta[:, 1], [.3, 0, -.3, 0, 0])
        np.testing.assert_allclose(delta[:, 2], [.3, -.9, .6, 0, 0])
        for widths in ([0, 4], [2, np.nan]):
            with self.assertRaises(ValueError):
                compression_fold(points, path, widths, depth=1, compression=.2)

    def test_section(self):
        x = np.array([0, 5, 5, 5, 10])
        y = np.array([0, 4, 5, 6, 10])
        s = section(
            x, y, [(0, 0), (10, 10)], [(-2, 0), (-1, -1), (0, 2), (1, 1), (2, 0)]
        )
        np.testing.assert_allclose(s, [0, -1, 2, 1, 0])

    def test_contraction(self):
        p = np.vstack((np.eye(3) * 0.0001, [5, 0, 0]))
        d, w = contract(p, [0, 0, 0], [1, 0, 0], [0, 0, 1], [2, 2, 2], 0.25)
        self.assertAlmostEqual(w[0], 0.25)
        self.assertAlmostEqual(np.linalg.det((p + d)[:3] / 0.0001), 1.0)
        self.assertLess(d[0, 0], 0)
        self.assertGreater(d[1, 1], 0)
        np.testing.assert_array_equal(d[3], 0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            contract(np.eye(3), [0, 0, 0], [1, 0, 0], [1, 0, 0], [2, 2, 2], 0.2)
        with self.assertRaises(ValueError):
            section(0, 0, [(1, 1), (1, 2)], [(0, 0), (1, 0)])


if __name__ == "__main__":
    unittest.main()


class LocalControls(unittest.TestCase):
    def test_compact(self):
        from surface_edit.tissue import compact_handles

        v = compact_handles(
            [[0, 0, 0], [1, 0, 0], [2, 0, 0]],
            [[0, 0, 0]] * 2,
            [[1, 1, 1]] * 2,
            [[1, 0, 0], [3, 0, 0]],
        )
        np.testing.assert_array_equal(v, [[2, 0, 0], [0, 0, 0], [0, 0, 0]])

    def test_drape(self):
        from surface_edit.strands import drape_strands

        uv = [[[1, 2], [3, 4]]]
        q = drape_strands(uv, lambda a: a.sum(1), [0, 0.5])
        np.testing.assert_allclose(q[0, :, 2], [3, 7.5])
        with self.assertRaises(ValueError):
            drape_strands(uv, lambda a: [0, np.nan], 0)
