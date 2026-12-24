"""Numerical regression checks for assembled, dressed performances."""

import unittest
from collections import Counter
import numpy as np
from operators.animated_socket import zipper, socket_weights, ordered_cycle
from operators.baked_eyeline import slide_closure
from operators.bound_motion import plan_step, reachable_arc, burst
from operators.groom_sweep import rake_paths
from operators.latent_shutter import LatentShutter
from operators.fiber_resolve import resolve, signals


class AnimatedAssembly(unittest.TestCase):
    def test_unequal_socket_rims(self):
        def ring(n, z):
            t = np.arange(n) * np.pi * 2 / n
            return np.c_[np.cos(t), 0.82 * np.sin(t), np.full(n, z)]

        lo, hi = ring(96, 0), np.roll(ring(204, 1)[::-1], 22, axis=0)
        order, facets = zipper(lo, hi)
        v = np.vstack([lo[order[0]], hi[order[1]]])
        faces = np.asarray(facets)
        a, b, c = v[faces].transpose(1, 0, 2)
        self.assertTrue(np.all((np.cross(b - a, c - a)[:, :2] * a[:, :2]).sum(1) > 0))
        edges = Counter(
            tuple(sorted((e[i], e[(i + 1) % 3]))) for e in faces for i in range(3)
        )
        self.assertEqual(Counter(edges.values()), Counter({1: 300, 2: 300}))
        with self.assertRaises(ValueError):
            ordered_cycle([(1, 2), (1, 3), (3, 2), (4, 5), (5, 6), (6, 4)])
        weights = socket_weights(np.linspace(-0.5, 1.5, 81))
        self.assertTrue((weights >= 0).all())
        np.testing.assert_allclose(weights.sum(1), 1, atol=1.0e-6)
        np.testing.assert_allclose(weights[[0, -1]], [[1, 0, 0, 0], [0, 0, 0, 1]])

    def test_lid_diffusion_excludes_the_globe(self):
        sphere = np.vstack((np.eye(3), -np.eye(3)))
        rest = np.vstack(
            (sphere, [[0.05, 0, 1], [0.02, 0, 1], [0, 0, 1], [0.01, 0, 0.9999]])
        )
        delta = np.zeros((1, len(rest), 3))
        delta[0, 6, 1] = 0.16
        delta[0, 0] = 0.1
        y = slide_closure(
            rest, [(6, 7), (7, 8), (6, 0)], delta, [np.arange(6)], iterations=5
        )
        self.assertTrue(np.isfinite(y).all())
        self.assertGreater(y[0, 8, 1], 0)
        np.testing.assert_allclose(y[0, :6], 0)
        np.testing.assert_allclose(y[0, 9], 0)

    def test_swing_releases_before_root_constraint(self):
        beats = (0, 14, 21, 41)
        feet = np.array(
            [
                [[0.17, 0.08, 0.085], [-0.17, -0.08, 0.085]],
                [[1.5, 0.08, 0.085], [1.15, -0.08, 0.085]],
            ]
        )
        hips = np.array([[0, 0, 0.9], [1.31, 0, 0.9]])
        offsets = {f: np.array([[0.082, 0, 0], [-0.082, 0, 0]]) for f in range(42)}
        lengths = np.array([0.85, 0.85])
        for lead in (0, 1):
            s = 1 if lead == 0 else -1
            track = plan_step(
                0, 41, hips * [s, 1, 1], feet[:, ::s] * [s, 1, 1], lead, beats
            )
            samples = reachable_arc(track, offsets, lengths, beats)
            for f, u, p, legs, *_ in samples:
                reach = np.linalg.norm(
                    np.array([k[0] for k in legs]) - p - offsets[f], axis=1
                )
                self.assertTrue((reach <= lengths + 1.0e-7).all())
                if f <= 14:
                    np.testing.assert_allclose(
                        legs[1 - lead][0], feet[0, 1] * [s, 1, 1], atol=1.0e-7
                    )
                if f >= 21:
                    np.testing.assert_allclose(
                        legs[lead][0], feet[1, 0] * [s, 1, 1], atol=1.0e-7
                    )
            height = np.array([row[2][2] for row in samples])
            np.testing.assert_allclose(
                np.diff(height[14:22], n=2), -9.81 / 24**2, atol=1.0e-7
            )
            self.assertLessEqual(height[22], height[21])
        with self.assertRaises(ValueError):
            burst(3, 0, 4, 4, 8)

    def test_groom_respects_fixed_roots(self):
        p = np.zeros((16, 17, 3), "f")
        p[:, :, 2] = np.linspace(1, 0.82, 17)
        p[:, :, 0] = np.linspace(-0.06, 0.06, 16)[:, None]
        r = np.full(p.shape[:2], 0.00008)
        a, b = rake_paths(p, r, 1.0, seed=7)
        np.testing.assert_array_equal(a[:, 0], p[:, 0])
        self.assertTrue((b[:, -1] < b[:, 0]).all())
        self.assertGreater(np.ptp(a[:, -1, 2]), 0.001)
        np.testing.assert_allclose(a, rake_paths(p, r, 1.0, seed=7)[0])

    def test_surface_occlusion(self):
        v = np.float32([[-3, -3, -1], [3, -3, -1], [0, 3, -1]])
        mesh = dict(projection=np.eye(4), body=v, radius0=np.full((1, 3), 0.01))
        p = np.float32([[[-0.32, 0, -2.0], [0, 0, -2], [0.32, 0, -2.0]]])
        f = np.int32([[0, 1, 2]])

        def signals_at(curve):
            return signals(dict(mesh, strand0=curve), f, (40, 56), fast=False)

        np.testing.assert_array_equal(signals_at(p), 0)
        p[:, :, 2] = -0.65
        sig = signals_at(p)
        self.assertGreater(sig[:, :, 0].max(), 0.0)
        img = np.full_like(sig, 51.0)
        np.testing.assert_array_equal(resolve(img, sig)[sig[:, :, 0] == 0], 51.0)

    def test_axial_motion(self):
        from operators.shot_bridge import axial_pass

        pos, scale = axial_pass([63, 21], [3, 4], 5, 2, recession=0.125)
        np.testing.assert_allclose(pos, [67.8, 27.4])
        self.assertAlmostEqual(scale, 0.8)
        with self.assertRaises(ValueError):
            axial_pass([5, 7], [1, 0], 1, -2, recession=0.5)

    def test_subpixel_shutter(self):
        bank = LatentShutter([[70, 140, 180], [200, 175, 86]], 8, lifetime=12)
        image = np.full((64, 420, 3), 73, "f")
        for k, anchor in enumerate([(121.32, 16.1), (133.92, 14.31)]):
            mask = np.zeros((64, 420), "uint8")
            mask[8:48, 120 + k * 13 : 130 + k * 13] = 255
            bank.add(k, image, mask, anchor)
        out = bank.composite(1, image)
        self.assertEqual(out.dtype, np.float32)
        self.assertGreater(np.ptp(out), 0.0)

    def test_exposure_is_partial_and_dies_even_after_stop(self):
        bank = LatentShutter([[100, 200, 180], [200, 100, 170]], 8, lifetime=6)
        base = np.full((66, 96, 3), 42, "f")
        for k, x in ((0, 10), (2, 48), (8, 48)):
            m = np.zeros((66, 96), "uint8")
            m[8:53, x : x + 24] = 255
            a = base.copy()
            a[m > 0] = 124
            bank.add(k, a, m, [x, 8])
        result = bank.composite(2, a)
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_allclose(result[14:47, 52:64], 124)
        self.assertGreater(abs(result[16:43, 13:27] - 42).mean(), 5.0)
        np.testing.assert_array_equal(bank.composite(8, a), a)
        with self.assertRaises(ValueError):
            bank.composite(1, a)


if __name__ == "__main__":
    unittest.main()
