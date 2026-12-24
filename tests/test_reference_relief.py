"""Tests for registered stage surfaces. No production assets or model downloads."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import cv2
import numpy as np

from operators import reference_relief as relief
from operators import reference_silhouette as shape


class ReferenceRelief(unittest.TestCase):
    def setUp(self):
        self.y, self.x = np.mgrid[-1:1:49j, -1:1:65j].astype("f")
        self.inv = 1.25 + 0.14 * self.x - 0.08 * self.y
        self.feature = np.exp(-8 * (self.x**2 + self.y**2))
        self.raw = dict(
            depth=1 / self.inv,
            normals=np.tile([0.0, 0.0, -1.0], (*self.x.shape, 1)),
            confidence=np.ones_like(self.x),
        )

    def test_screened_boundary(self):
        target = 1.8 * self.y + 0.2 * self.x
        got = relief.integrate(target, *np.gradient(target), 0.02)
        np.testing.assert_allclose(got, target, atol=2e-5)
        with self.assertRaises(ValueError):
            relief.integrate(target, target, target, 0)

    def test_orientation_and_tilt(self):
        for mode in ["plane", "edges"]:
            plane = relief.solve(self.raw, (2.0, 1.5), 0.12, support=mode)
            self.assertLess(float(plane.max()), 0.001)
        self.raw["depth"] = 1 / (self.inv + 0.35 * self.feature)
        self.raw["depth"][9, 10] = np.nan
        self.raw["normals"][1, 1] = np.inf
        for mode in ["plane", "edges"]:
            h = relief.solve(self.raw, (2.0, 1.5), 0.12, support=mode)
            self.assertTrue(np.isfinite(h).all())
            self.assertGreater(h[24, 32], np.median(h) + 0.025)
            self.assertLessEqual(h.max(), 0.12001)
        self.raw["confidence"].fill(0.0)
        with self.assertRaisesRegex(ValueError, "insufficient"):
            relief.solve(self.raw, (2, 1.5), 0.12)

    def test_tessellation_area_and_open_edges(self):
        h = 0.06 * self.feature + 0.015 * self.y
        p, f, uv = relief.tessellate(h, (2.0, 1.5), pitch=0.25, error=0.001)
        self.assertGreater(len(f), 2 * 8 * 6)
        a, b, c = p[f].transpose(1, 0, 2)
        area = np.cross(b - a, c - a)[:, 2] / 2
        self.assertTrue((area > 0).all())
        self.assertAlmostEqual(float(area.sum()), 3.0, places=5)
        rim = np.c_[f.ravel(), np.roll(f, -1, axis=1).ravel()]
        pairs, count = np.unique(np.sort(rim, axis=1), axis=0, return_counts=True)
        self.assertLessEqual(count.max(), 2)
        middle = uv[pairs[count == 1]].mean(1)
        self.assertTrue(((middle == 0) | (middle == 1)).any(1).all())
        self.assertGreater(p[uv[:, 1] == 0, 2].mean(), p[uv[:, 1] == 1, 2].mean())
        with self.assertRaises(ValueError):
            relief.tessellate(h * (np.nan), (2.0, 1.5), pitch=0.25, error=0.001)

    def test_export_maps_weak_confidence(self):
        rgb = np.repeat((90 + 90 * self.feature).astype("uint8")[:, :, None], 3, axis=2)
        self.raw["confidence"].fill(0.11)
        with TemporaryDirectory() as tmp:
            info = relief.build(
                rgb, self.raw, (2.0, 1.5), 0.1, tmp, pitch=0.1, error=0.006
            )
            with np.load(Path(tmp) / "surface.npz") as model:
                self.assertEqual(len(model["f"]), info["triangles"])
                self.assertTrue(np.isfinite(model["p"]).all())
            for k in ("diff", "rough", "nor_gl"):
                im = cv2.imread(str(Path(tmp) / (k + ".png")))
                self.assertEqual(im.shape, rgb.shape)
                self.assertGreater(im.mean(), 0)
            with self.assertRaises(ValueError):
                relief.build(
                    rgb[:24], self.raw, (2, 1.5), 0.13, tmp, pitch=0.25, error=0.003
                )

    def test_meter(self):
        a = np.full((8, 6, 3), 126, "uint8")
        b = np.full((6, 7, 3), 86, "uint8")
        m = np.ones(a.shape[:2], bool)
        n = np.ones(b.shape[:2], bool)
        self.assertGreater(relief.meter(a, b, m, n), 1.0)
        self.assertAlmostEqual(relief.meter(b, a, n, m, bound=0.31), -0.31)
        with self.assertRaises(ValueError):
            relief.meter(b, a, m, n)

    def test_view_fit(self):
        p = np.random.default_rng(4).uniform([-2.0, 2.0, 0], [3.0, 9.0, 4.0], (25, 3))
        u = 720 * (p[:, 0] - 0.8) / (p[:, 1] + 1)
        v = -720 * (p[:, 2] - 1.25) / (p[:, 1] + 1)
        q = np.c_[u + 360, v + 216 + 36]
        params, residual = relief.frame_vertical(
            p, q, (720, 432), [1, -1.5, 1.5, 1.46, 32, 0]
        )
        self.assertLess(abs(residual).max(), 1e-4)
        np.testing.assert_allclose(
            params, [0.8, -1, 1.25, np.pi / 2, 36, 0.05], atol=1e-5
        )
        with self.assertRaises(ValueError):
            relief.frame_vertical(np.ones_like(p), q, (720, 432), params)

    def test_silhouette_and_holes(self):
        image = np.full((100, 80, 3), 225, "uint8")
        image[8:92, 20:60] = 12
        image[27:70, 28:52] = 225
        image[1:4, 1:4] = 12
        box = (0, 0, 80, 100)
        m = shape.component(image, box)
        self.assertTrue(m[15, 25])
        self.assertFalse(m[2, 2])
        self.assertFalse(m[48, 40])
        paths = shape.pierced(image[:, :, 0], box, black_level=20)
        self.assertEqual(len(paths), 2)
        self.assertLessEqual(np.abs(np.vstack(list(paths.values()))).max(), 0.5)
        data = shape.axial(image, box, height=0.6)
        self.assertAlmostEqual(np.ptp(data["p"][:, 2]), 0.6)
        self.assertEqual(data["uv"].shape, (*data["f"].shape, 2))
        self.assertTrue(np.isfinite(data["uv"]).all())
        with self.assertRaises(ValueError):
            shape.pierced(np.zeros((100, 80), "uint8"), box)
        with self.assertRaises(ValueError):
            shape.component(image, (-1, 0, 30, 40))
