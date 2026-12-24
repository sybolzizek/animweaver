import unittest
import numpy as np
from operators.asset_inverse import triangulate, perimeter, feedback
from operators.asset_rgb import turntable


class Inverse(unittest.TestCase):
    def setUp(self):
        im = np.zeros((100, 100, 3), "uint8")
        im[20:80, 20:80] = 160
        self.images = [im] * 10
        self.views = turntable(self.images)
        self.spec = dict(
            basis=[[1, 0, 0], [0, 0, 1], [0, -1, 0]],
            origin=[0, 0, 0],
            phase=0.0,
            radius=0.15,
            depth=0.1,
            sides=6,
        )

    def test_recovery(self):
        p = np.array([0.21, -0.02, 0.031])
        xy = [v.pixels(p) for v in self.views]
        np.testing.assert_allclose(triangulate(self.views, xy), p, atol=1e-6)
        with self.assertRaises(ValueError):
            triangulate(self.views[:1], xy[:1])

    def test_profile(self):
        q = perimeter(self.spec, 1)
        np.testing.assert_allclose(q[:, 1], -0.1)
        self.assertAlmostEqual(q[:, 0].max(), 0.15)

    def test_render_feedback(self):
        blank = np.zeros_like(self.images[0])
        report = feedback(
            self.views,
            self.images,
            {"baseline": {0: blank}, "same": {0: self.images[0]}},
            [self.spec],
        )
        self.assertEqual(report["winner"], "same")
