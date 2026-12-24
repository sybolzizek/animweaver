"""Checks for a registered limb, photometric flags and a native fringe."""

from math import pi
import unittest
import numpy as np
from operators.arm_envelope import envelopes
from operators.groom_sweep import feather_tips
from operators.practical_light import flag_transmission


def fixture(unit=1, offset=0):
    n = 32
    z, a = np.meshgrid(
        np.linspace(-0.22, 1.1, 37), np.arange(n) * 2 * pi / n, indexing="ij"
    )
    cyl = np.stack([0.20 * np.cos(a), 0.20 * np.sin(a), z], axis=-1).reshape(-1, 3)
    i = np.arange(len(cyl) - n)
    j = i // n * n + (i + 1) % n
    f = np.vstack([np.c_[i, j, i + n], np.c_[j, j + n, i + n]])
    e = f[:, [0, 1]]
    e = np.vstack([e, f[:, [1, 2]], f[:, [2, 0]]])
    w = np.zeros((len(cyl), 2))
    w[cyl[:, 2] < 0.97, 0] = 1.0
    joints = np.float64([[0, 0, 0], [0, 0, 1], [0, 0.75, 1.8]])

    def sector(start, end, direction):
        h, t = np.meshgrid(
            np.linspace(start, end, 23), direction + np.linspace(-0.44, 0.44, 21)
        )
        r = 0.12 + 0.025 * np.sin((h - start) / (end - start) * pi)
        pos = np.stack([np.cos(t) * r, np.sin(t) * r, h], -1).reshape(-1, 3)
        return pos * unit + offset, np.zeros(h.size)

    atlas = {
        "acromial part of deltoid": sector(-0.16, 0.33, 0.0),
        "long head of biceps brachii": sector(0.28, 0.79, pi / 2),
        "lateral head of triceps brachii": sector(0.26, 0.79, -pi / 2),
    }
    return cyl * unit + offset, f, e, w, joints * unit + offset, atlas


class LimbPerformance(unittest.TestCase):
    def test_registered_bellies_and_unweighted_seam(self):
        args = fixture()
        rest, active, stations = envelopes(*args)
        p, tri, _, w, _, _ = args
        self.assertTrue(0.44 < stations["long head of biceps brachii"][1] < 0.62)
        self.assertGreater(rest[p[:, 2] < 0.25, 0].max(), 0.032)
        self.assertGreater(active[p[:, 1] > 0.12, 1].max(), 0.016)
        self.assertLess(
            np.min((active[p[:, 1] < -0.12] * p[p[:, 1] < -0.12, :])[:, :2].sum(1)), 0
        )
        np.testing.assert_array_equal(rest[w[:, 0] == 0], 0)
        np.testing.assert_array_equal(active[w[:, 0] == 0], 0)

        def area(q):
            a, b, c = q[tri].transpose(1, 0, 2)
            return np.cross(b - a, c - a)

        for gain in (0.0, 0.5, 1.0):
            dot = (area(p) * area(p + rest + gain * active)).sum(1)
            self.assertTrue(np.all(dot > 0))

    def test_subject_scale_and_origin(self):
        a, b, _ = envelopes(*fixture())
        x, y, _ = envelopes(*fixture(10.0, np.array([12.0, 45.0, -6.0])))
        np.testing.assert_allclose(a, x / 10, atol=5e-6)
        np.testing.assert_allclose(b, y / 10, atol=5e-6)

    def test_reject_misregistered_biceps(self):
        args = fixture()
        k = "long head of biceps brachii"
        pts, t = args[-1][k]
        args[-1][k] = (pts + [0, 0, 2], t)
        with self.assertRaisesRegex(ValueError, "outside"):
            envelopes(*args)
        args[-1][k] = (pts, np.ones_like(t))
        with self.assertRaisesRegex(ValueError, "contractile"):
            envelopes(*args)

    def test_fibre_geometry(self):
        p = np.zeros((180, 26, 3), "f")
        p[:, :, 0] = np.linspace(-0.023, 0.023, len(p))[:, None]
        p[:, :, 2] = -0.14 * np.linspace(0, 1, p.shape[1]) ** 1.45
        r = np.full(p.shape[:2], 0.000047, "f")
        q, t = feather_tips(p, r, 1, seed=2)
        np.testing.assert_allclose(p[:, 0], q[:, 0], atol=1e-7)
        self.assertLess(t[:, -1].max(), r[:, -1].min() * 0.26)
        self.assertGreater(np.std(q[:, -1, 2]), 0.006)
        self.assertTrue(np.all(np.diff(q[:, :, 2], axis=1) < 0))
        np.testing.assert_array_equal(q, feather_tips(p, r, 1, seed=2)[0])
        np.testing.assert_allclose(
            q, feather_tips(p * 10, r * 10, 0.1, seed=2)[0] / 10, atol=2e-7
        )
        with self.assertRaises(ValueError):
            feather_tips(p, -r, 1)

    def test_strip_flux(self):
        self.assertAlmostEqual(flag_transmission(pi), 1)
        self.assertLess(flag_transmission(0.9), 0.08)
        self.assertTrue(
            np.all(
                np.diff([flag_transmission(a) for a in np.linspace(0.001, pi, 45)]) > 0
            )
        )
        with self.assertRaises(ValueError):
            flag_transmission(0)
