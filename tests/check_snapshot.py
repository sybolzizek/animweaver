"""Regression for evaluated topology and stable fan diagonals."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators"))
from surface_edit.blender_snapshot import paired_patch


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.a = dict(
            positions=np.eye(5, 3),
            sizes=np.array([4, 3]),
            corners=np.array([0, 1, 2, 3, 3, 2, 4]),
        )
        self.mask = np.arange(5) < 4

    def test_quad(self):
        p, q, f, ids = paired_patch(
            self.a, dict(self.a, positions=self.a["positions"] + 1), self.mask
        )
        np.testing.assert_array_equal(f, [[0, 1, 2], [0, 2, 3]])
        np.testing.assert_array_equal(ids, [0, 1, 2, 3])
        np.testing.assert_array_equal(q, p + 1)

    def test_changed(self):
        with self.assertRaises(ValueError):
            paired_patch(
                self.a, dict(self.a, corners=self.a["corners"][::-1]), self.mask
            )

    def test_empty(self):
        with self.assertRaises(ValueError):
            paired_patch(self.a, self.a, ~self.mask)
