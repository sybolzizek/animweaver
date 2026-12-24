from unittest import TestCase
import numpy as np
from operators.asset_surface import observe_depth, carrier, fit, validate, fuse


class Asset(TestCase):
    def test_metric(self):
        K = np.array([[100, 0, 32], [0, 100, 32], [0, 0, 1]])

        def view(dx):
            m = np.eye(4)
            m[:3, 3] = [dx, 0, 0.25]
            return observe_depth(K, m, np.full((65, 65), 1.25))

        v = view(0)
        p, f = carrier(v, stride=4)
        np.testing.assert_allclose(p[:, 2], 1.0)
        with self.assertRaises(ValueError):
            fuse({1: v, 2: v}, voxel=0.02)
        t = fuse({1: v, 2: view(0.06)}, voxel=0.019, stride=2)
        r = fit(
            p + [0, 0, 0.018],
            f,
            t,
            radius=0.11,
            limit=0.03,
            validation={3: view(-0.03)},
        )
        self.assertEqual(r["validation"]["winner"], "candidate")
        self.assertEqual(
            validate(p, p + [0, 0, 0.012], {0: v}, tolerance=0.04)["winner"], "base"
        )
        self.assertTrue(np.array_equal(r["faces"], f))

    def test_masks(self):
        z = np.ones((24, 24))
        z[:, 12:] = 2
        v = observe_depth(np.eye(3), np.eye(4), z)
        self.assertFalse(v.confidence[:, 11:13].any())
        p, f = carrier(v, stride=2)
        self.assertLess(np.ptp(p[f, 2], axis=1).max(), 0.01)
