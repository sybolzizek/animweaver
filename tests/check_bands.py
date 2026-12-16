import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators"))
from surface_edit.bands import band_field


class BandTest(unittest.TestCase):
    def test_barriers(self):
        p = np.array(
            [
                [1.0, 0, 0],
                [2, 0, 0],
                [1, 1, 0],
                [1, 0, 0.01],
                [2, 0, 0.01],
                [1, 1, 0.01],
            ]
        )
        f = np.array([[0, 1, 2], [3, 4, 5]])
        d = band_field(p, f, [0, 1], [-1, -2], [0], [1, 1, 0, 1, 1, 1], radius=3)
        self.assertLess(d[1], 0)
        np.testing.assert_array_equal(d[2:], 0)
        np.testing.assert_allclose(
            band_field(
                p * [-1, 1, 1], f, [0, 1], [-1, -2], [0], [1, 1, 0, 1, 1, 1], radius=3
            ),
            -d,
        )

    def test_invalid(self):
        with self.assertRaises(ValueError):
            band_field(
                np.eye(3),
                np.array([[0, 1, 2]]),
                [0, 1],
                [1, 2],
                [0],
                [0, 1, 1],
                radius=2,
            )
