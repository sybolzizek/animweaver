import unittest
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators/surface_edit"))
from stacking import aligned_displacements


class Stacking(unittest.TestCase):
    def test_overlap_and_cancellation(self):
        total, extra = aligned_displacements(
            [[[1, 0, 0], [2, 0, 0]], [[2, 0, 0], [-2, 0, 0]]], [-2, 0, 0]
        )
        np.testing.assert_allclose(total, [-3, 0])
        np.testing.assert_allclose(extra, [1, 0])
