import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators"))
from surface_edit.spans import audit_images, span_report
from surface_edit.differential import sample_grid_field


class Tests(unittest.TestCase):
    def test_views(self):
        g = {"a": [(0, 1)]}

        def pts(x):
            return np.array([[0, 0], [x, 0]])

        a, b, c = map(pts, [4, 6, 7])
        r = audit_images([(a, b, a), (a, b, c)], lambda x: x, groups=g)
        self.assertEqual(r["review"], {"a": "conflict"})
        self.assertEqual(span_report(a, b, groups=g)["a"]["offset"], -1)
        self.assertEqual(
            audit_images([(a, b, c)], lambda x: None, groups=g)["review"]["a"],
            "missing",
        )

    def test_grid(self):
        v = np.arange(12.0).reshape(2, 2, 3)
        np.testing.assert_allclose(
            sample_grid_field(v, [[0.5, 0.5]], order=1), [[4.5, 5.5, 6.5]]
        )
