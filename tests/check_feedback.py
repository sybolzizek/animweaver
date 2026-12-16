import unittest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators"))
from surface_edit.projection import registered_offsets


class Feedback(unittest.TestCase):
    def test_mask_and_robust_weight(self):
        m = np.diag([2.0, 2.0, 1.0])[:, [0, 1, 2, 2]]
        m[2, 2] = 0
        p = np.zeros((3, 3))
        a = np.zeros((3, 2))
        b = [[10, 0], [3, 4], [np.nan, 0]]
        d, r = registered_offsets(
            p, [(m, a, b, 1), (m, a, a, 1)], cutoff=1, holdout=[False, True, False]
        )
        np.testing.assert_allclose(d, [[10 / 11, 0, 0], [0, 0, 0], [0, 0, 0]])
        self.assertEqual(r[0], dict(used=1, held=1, mean_error=5.0))
        m[2, 2] = 1
        with self.assertRaises(ValueError):
            registered_offsets(p, [(m, a, b, 1)], cutoff=1)
