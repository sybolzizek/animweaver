"""The paired rig must remain equivariant and muscle response independent of camera orientation."""

import unittest
import numpy as np
from operators.shoulder_motion import solve, track, effort
from operators.tissue_transfer import attachment_keys
from operators.girdle_fit import muscle_shape
from operators.worn_surface import normals


class Shoulder(unittest.TestCase):
    def test_anticipate_contact(self):
        from operators.arm_clearance import angular_envelope

        samples = np.array([0.0, 0.3, 0.0, 0.0, 0.0, 0.7, 0.0])
        for r in (0.3, 1.0, 2.0, 3.1, 6.0, 15.0):
            t = np.arange(len(samples))
            kernel = 0.5 + 0.5 * np.cos(np.pi * np.minimum(1, abs(t[:, None] - t) / r))
            out = angular_envelope(samples, radius=r)
            np.testing.assert_allclose(out, (samples * kernel).max(1))
            self.assertTrue(np.all(out >= samples))
        with self.assertRaises(ValueError):
            angular_envelope([0.0, -0.3], radius=3.0)

    def setUp(self):
        self.arm = np.array(
            [[0.03, 0, 1.35], [0.19, 0, 1.37], [0.23, 0, 1.13], [0.24, -0.08, 0.92]]
        )
        self.blade = np.array([[0.13, 0.08, 1.35], [0.1, 0.10, 1.21]])
        self.a = np.radians(
            [[0, 70, 0, 0], [75, 110, 25, 16], [132, 35, 8, -6], [0, 35, 0, 0]]
        )
        self.t = np.zeros((2, 2, 4, 4))
        self.t[:, 0, 0] = [0.02, -0.08, 1.2, 1]
        self.t[0, 1, 3] = [0.21, -0.04, 1.28, 1]
        self.t[1, 1, 2] = [0.15, 0.08, 1.32, 1]

    def test_mirror_neutral_and_length(self):
        x = solve(self.arm, self.blade, self.t, self.a)
        reflection = np.diag([-1, 1, 1])
        y = solve(
            self.arm @ reflection,
            self.blade @ reflection,
            self.t * [-1, 1, 1, 1],
            self.a,
        )
        for key in ("clavicle", "blade", "upper", "lower"):
            np.testing.assert_allclose(x[key][0], np.eye(3), atol=1e-9)
            np.testing.assert_allclose(x[key][-1], np.eye(3), atol=1e-9)
            np.testing.assert_allclose(
                reflection @ x[key] @ reflection, y[key], atol=1e-9
            )
            np.testing.assert_allclose(np.linalg.det(x[key]), 1.0, atol=1e-10)
        np.testing.assert_allclose(x["slide"] @ reflection, y["slide"], atol=1e-9)
        np.testing.assert_allclose(
            np.linalg.norm(x["joint"] - self.arm[0], axis=1),
            np.linalg.norm(self.arm[1] - self.arm[0]),
        )
        self.assertGreater(np.max(abs(x["slide"])), 0.001)

    def test_muscles_influence_pose(self):
        off = solve(self.arm, self.blade, self.t, self.a, feedback=0.0)
        on = solve(self.arm, self.blade, self.t, self.a)
        np.testing.assert_allclose(off["correction"], 0.0, atol=1e-10)
        self.assertGreater(abs(on["correction"]).max(), 1e-4)
        self.assertLess(on["cost"].mean(), off["cost"].mean())
        np.testing.assert_allclose(on["upper"], off["upper"])
        np.testing.assert_allclose(
            effort(self.t, np.tile(np.eye(4)[:3], (4, 1, 1))), 0.0, atol=1e-12
        )

    def test_attachment_and_fallback(self):
        keys = ["spine01", "shoulder01.L"]
        palette = keys + ["scapula.L"]
        self.assertEqual(attachment_keys("trapezius", keys, keys), keys)
        self.assertEqual(
            attachment_keys("trapezius", keys, palette), ["spine01", "scapula.L"]
        )
        self.assertEqual(
            attachment_keys("clavicular part of deltoid", keys, palette), keys
        )

    def test_invalid_angles_and_track(self):
        np.testing.assert_allclose(
            track([1, 3, 5], [[1, 0], [5, 90]]).ravel(), [0, np.pi / 4, np.pi / 2]
        )
        self.a[0, 2] = np.pi
        with self.assertRaises(ValueError):
            solve(self.arm, self.blade, self.t, self.a)

    def test_profile_validation(self):
        n = normals(self.arm, [[0, 1, 2], [0, 2, 3]])
        part = ("test", self.arm, [], np.empty((4, 0)), np.zeros(4))
        for profile in ({"none": (0.005, 0.5, 1)}, {"test": (0.004, 1.0, 2)}):
            with self.assertRaises(ValueError):
                muscle_shape(self.arm, n, [], [part], profile)


if __name__ == "__main__":
    unittest.main()
