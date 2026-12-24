import unittest
import numpy as np
from operators.clearance import cross_stop
from operators.mocap import sole_offsets


class TestClearance(unittest.TestCase):
    def test_no_invalid_rail(self):
        for h in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                cross_stop(None, None, None, None, distance=1, height=h)

    def test_toes_rotate_about_ball(self):
        skin = np.array([[0.1, 0.0, 0.0], [0.1, -0.25, 0.0], [-0.1, -0.3, 0.0]])
        ankle = np.array([0.1, 0.0, 0.1])
        ball = np.array([0.1, -0.15, 0.0])
        f = np.repeat(np.eye(3)[None], 2, axis=0)
        toe = f.copy()
        toe[1] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        offsets = sole_offsets(skin, ankle, ball, f, toe, 0)
        np.testing.assert_allclose(offsets[0], skin[:2] - ankle)
        np.testing.assert_allclose(offsets[1, :, 2], [-0.1, 0.0], atol=1e-8)
