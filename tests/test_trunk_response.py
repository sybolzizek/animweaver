"""NumPy-only regression for material-space trunk response and its guards."""

import unittest
import numpy as np

from operators.tissue_contact import TrunkResponse, capped_volume, trunk_response


def skin():
    # Open elliptical rings. No atlas, rig, Blender scene or test clip.
    a, z = np.meshgrid(np.arange(36) * np.pi / 18, np.linspace(0, 1, 91))
    x = np.interp(
        z, [0.5, 0.6, 0.76, 0.81, 0.86, 1], [0.135, 0.116, 0.158, 0.206, 0.055, 0.07]
    ) * np.cos(a)
    y = np.interp(
        z, [0.5, 0.72, 0.81, 0.86, 1], [0.085, 0.104, 0.092, 0.055, 0.07]
    ) * np.sin(a)
    i = np.arange(z.size).reshape(z.shape)
    j = np.roll(i, -1, axis=1)
    faces = np.stack((i[:-1], j[:-1], j[1:], i[1:]), -1).reshape(-1, 4)
    return np.stack((x, y, z * 1.8), -1).reshape(-1, 3), faces


class TestTrunk(unittest.TestCase):
    def setUp(self):
        self.rest, self.faces = skin()
        self.solver = TrunkResponse(self.rest, self.faces)

    def test_scrambled_rims(self):
        # Arbitrarily indexed cylinder. Each rim must have one shared cap.
        n = 12
        angle = np.arange(n) * (2 * np.pi / n)
        p = np.empty((2 * n, 3))
        top, bottom = np.random.default_rng(2).permutation(2 * n).reshape(n, 2).T
        p[bottom] = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(n)))
        p[top] = p[bottom] + [0, 0, 1]
        u, v = np.roll(top, -1), np.roll(bottom, -1)
        f = np.vstack((np.column_stack((top, bottom, v)), np.column_stack((top, v, u))))
        np.testing.assert_allclose(capped_volume(p[None], f), 3.0)

    def test_volume_and_rotation(self):
        p = self.rest
        r = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        shift = np.array([3.0, -2.0, 1.0])
        rigid = p @ r + shift
        np.testing.assert_array_equal(self.solver(rigid)[0], rigid)
        for scale in (0.974, 1.03):
            posed = p * scale
            out, report = self.solver(posed)
            for region in report["regions"].values():
                self.assertAlmostEqual(region["before"], scale**3 - 1)
                self.assertLess(abs(region["after"]), 0.15 * abs(region["before"]))
                self.assertGreater(region["peak_mm"], 0.1)
            self.assertLessEqual(report["peak_mm"], 8.00001)
            self.assertEqual(report["flips"], 0)
            moved, _ = self.solver(posed @ r + shift)
            np.testing.assert_allclose(moved, out @ r + shift, atol=1.0e-10)

    def test_bend_and_twist(self):
        x, y, z = self.rest.T
        # Inextensible neutral axis, shortened concave side, extended convex side.
        angle = (z - 1.0) * 1.4
        twist = 0.5 * angle
        u = x * np.cos(twist) - y * np.sin(twist)
        v = y * np.cos(twist) + x * np.sin(twist)
        posed = np.column_stack(
            ((0.7 + u) * np.cos(angle), v, (0.7 + u) * np.sin(angle))
        )
        out, report = self.solver(posed)
        radial = np.column_stack((np.cos(angle), np.zeros(len(z)), np.sin(angle)))
        change = ((out - posed) * radial).sum(1)
        abdomen = (z > 1.0) & (z < 1.15)
        # Concave side expands and convex side narrows along the bend radius.
        self.assertLess(change[abdomen & (x < -0.09)].mean(), -0.0003)
        self.assertLess(change[abdomen & (x > 0.09)].mean(), -0.0003)
        self.assertGreaterEqual(report["min_area_ratio"], 0.19999)
        for region in report["regions"].values():
            self.assertGreater(region["peak_mm"], 0.1)

    def test_mask_and_guard(self):
        p, f = self.rest, self.faces
        posed = p * 0.8
        mask = (p[:, 0] > 0).astype(float)
        out, report = trunk_response(p, posed, f, mask=mask, limit=0.002)
        np.testing.assert_array_equal(out[mask == 0], posed[mask == 0])
        np.testing.assert_array_equal(self.solver(posed, strength=0)[0], posed)
        np.testing.assert_array_equal(self.solver(posed, limit=0)[0], posed)
        self.assertAlmostEqual(report["peak_mm"], 2.0)
        # Tight post-skinning creases and an aggressive correction request.
        posed[::2, 0] *= 0.65
        _, guard = self.solver(posed, limit=0.1)
        self.assertEqual(guard["flips"], 0)
        self.assertGreaterEqual(guard["min_area_ratio"], 0.19999)

    def test_partial_skin_and_fractional_mask(self):
        p, f = self.rest, self.faces
        posed = 0.992 * p
        full, _ = self.solver(posed)
        keep = (p[:, 2] > 0.8) & (p[:, 2] < 1.67)
        cropped = np.cumsum(keep) - 1
        quads = cropped[f[keep[f].all(1)]]
        q, report = trunk_response(
            p[keep], posed[keep], quads, stature=(0, 1.8), mask=np.full(keep.sum(), 0.5)
        )
        np.testing.assert_allclose(q, ((posed + full) * 0.5)[keep], atol=1.0e-11)
        for region in report["regions"].values():
            self.assertLess(abs(region["after"]), abs(region["before"]))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            self.solver(self.rest[:-1])
        with self.assertRaises(ValueError):
            self.solver(self.rest, strength=1.1)
        with self.assertRaises(ValueError):
            TrunkResponse(self.rest, self.faces, mask=np.full(len(self.rest), np.nan))


if __name__ == "__main__":
    unittest.main()
