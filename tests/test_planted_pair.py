import unittest
import numpy as np
from operators.stance import planted_pair
from operators.tissue_transfer import leg_region


class Load(unittest.TestCase):
    def setUp(self):
        a = np.array([[0.1, 0, 0.95], [0.14, -0.08, 0.5], [0.18, -0.02, 0.08]])
        self.legs = np.stack([a, a * [-1, 1, 1]])

    def test_bilateral(self):
        shifts = [
            [0, 0, 0],
            [0.12, 0.13, -0.21],
            [-0.12, 0.13, -0.21],
            [0, 0, -1],
            [0, 0, 0.1],
        ]
        delta, out = planted_pair(self.legs, shifts)
        self.assertGreater(delta[3, 2], -1)
        self.assertLess(delta[4, 2], 0.1)
        for (hip, knee, ankle), side in zip(self.legs, "LR"):
            mid, r1, r2 = out[side]
            np.testing.assert_allclose(mid, hip + delta + r1 @ (knee - hip), atol=1e-7)
            np.testing.assert_allclose(
                mid + r2 @ (ankle - knee), np.tile(ankle, (5, 1)), atol=1e-7
            )
        np.testing.assert_allclose(out["L"][0][1], out["R"][0][2] * [-1, 1, 1])
        with self.assertRaises(ValueError):
            planted_pair(self.legs, [[2, 0, 0]])

    def test_masks(self):
        w = dict(zip(("root", "upperleg01.L", "lowerleg01.L", "foot.L"), np.eye(4)))
        np.testing.assert_array_equal(leg_region("Gluteus maximus", w), [1, 1, 0, 0])
        np.testing.assert_array_equal(leg_region("Rectus femoris", w), [0, 1, 0, 0])
        np.testing.assert_array_equal(leg_region("Gastrocnemius", w), [0, 0, 1, 0])

    def test_mass_centroid(self):
        from operators.stance import volume_balance

        vertices = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0], [0, 0, 2]], float)
        faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
        x = np.repeat(vertices[None], 5, axis=0)
        for t in (faces, faces[:, ::-1]):
            report = volume_balance(x, t, 24)
            np.testing.assert_allclose(report["volume"], 4 / 3)
            np.testing.assert_allclose(report["centre"][0], [0, -0.25, 0.5])
            self.assertTrue((report["margin"] > 0).all())
        with self.assertRaises(ValueError):
            volume_balance(x, faces[1:], 24)
        with self.assertRaises(ValueError):
            flipped = faces.copy()
            flipped[0] = flipped[0, ::-1]
            volume_balance(x, flipped, 24)

    def test_asymmetric_straight_legs(self):
        legs = self.legs.copy()
        legs[:, 1] = (legs[:, 0] + legs[:, 2]) / 2
        legs[1, 0, 2] -= 0.06
        legs[1, 1] = (legs[1, 0] + legs[1, 2]) / 2
        d, out = planted_pair(legs, [[0, 0, 0], [0.02, 0.03, -0.22]])
        for s, (a, b, c) in zip("LR", legs):
            knee, r1, r2 = out[s]
            self.assertLess(knee[1, 1], c[1])
            np.testing.assert_allclose(
                a + d + r1 @ (b - a) + r2 @ (c - b), [c, c], atol=1e-6
            )

    def test_correction_with_fixed_height(self):
        from operators.stance import volume_balance, support_shift

        try:
            import osqp
        except ImportError:
            self.skipTest("OSQP unavailable")
        self.assertTrue(osqp.OSQP)
        x = np.tile(
            np.array([[-0.1, -0.1, 0], [0.1, -0.1, 0], [0, 0.1, 0], [0, 0, 2.0]]),
            (25, 1, 1),
        )
        x[:, 3, 0] = 0.4 * np.sin(np.linspace(0, np.pi, 25)) ** 2
        faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
        self.assertLess(volume_balance(x, faces, 12)["margin"].min(), 0)
        xy = support_shift(x, faces, 12, response=0.25, max_shift=0.6)
        x[:, 3, :2] += xy
        self.assertGreater(volume_balance(x, faces, 12)["margin"].min(), 0)
