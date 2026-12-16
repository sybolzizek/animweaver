import unittest
import numpy as np

from operators.portrait_run.binocular import (
    fixation,
    visible_arc,
    bundle,
    ring_directions,
)
from operators.portrait_run.render_constraints import error, prior_images
from operators.portrait_run.strand_sheet import crown_envelope
from operators.surface_edit.component_fit import OpticalAssembly


class TestPortraitFeedback(unittest.TestCase):
    def test_camera_down_with_roll(self):
        for angle in [-0.21, 0, 0.6]:
            c, s = np.cos(angle), np.sin(angle)
            cam = np.array([[c, s, 0.0, 0.0], [s, -c, 0.0, 0.0]]) * 2.0
            basis = np.eye(2)
            local = ring_directions(cam, basis)
            np.testing.assert_allclose(local @ cam[:, :2].T, 2 * basis, atol=1.0e-10)
            self.assertLess(local[1, 1], 0)

    def test_crown(self):
        scalp = np.array([[0, 0, 0], [0, 0, 1.0]])
        curves = np.array([[[0, 0, 0.8], [0, 0, 1.24], [0, 0, 1.34], [0, 0, -1.0]]])
        output = crown_envelope(curves, scalp, [0, 0, 2])
        np.testing.assert_array_equal(output[:, [0, 3]], curves[:, [0, 3]])
        self.assertTrue(1 < output[0, 1, 2] < output[0, 2, 2] < 1.24)
        with self.assertRaises(ValueError):
            crown_envelope(curves, scalp, [0, 0, 0])

    def test_scale_and_roll(self):
        rng = np.random.default_rng(454)
        xy = rng.normal(size=(478, 2)) * 80
        current = xy @ np.array([[0.0, -1.6], [1.6, 0.0]]) + [64, 56]
        np.testing.assert_allclose(error(xy, current), 0, atol=1e-10)
        current[291] += 2
        self.assertGreater(np.linalg.norm(error(xy, current)[291]), 1)
        np.testing.assert_allclose(error(xy, current)[61], 0, atol=1e-10)

    def test_identity_mismatch(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "input.json").write_text('{"sheet":"other.png"}')
            with self.assertRaises(ValueError):
                prior_images(p, p / "self.png", None)

    def test_focus(self):
        c = np.array([[30.0, 0, 0], [-30.0, 0, 0]])
        v = fixation(c, [0, 0, 1])
        np.testing.assert_allclose(np.tan(v[:, 0]), [-0.03, 0.03])
        np.testing.assert_allclose(fixation(c, [0, 0, 0]), 0)

    def test_bundle(self):
        pts = np.zeros((478, 2))
        curves = {}
        pairs = []
        rng = np.random.default_rng(4)
        for sign, k, i in [(1, 473, 0), (-1, 468, 10)]:
            c = np.array([sign * 30.0, 0.0, 0.0])
            xy = c[:2]
            pts[k : k + 5] = xy + np.array(
                [[0, 0], [5.9, 0], [0, 5.9], [-5.9, 0], [0, -5.9]]
            )
            pts[i : i + 4] = xy + [[-12, -3], [12, -3], [-12, 3], [12, 3]]
            curves[sign] = ([i, i + 1], [i + 2, i + 3], k)
            u, arc, ok = visible_arc(pts, *curves[sign])
            self.assertGreater(ok.sum(), 0)
            self.assertLess(ok.sum(), len(arc))
            offsets = rng.normal(size=(80, 3))
            shell = c + 13 * offsets / np.linalg.norm(offsets, axis=1)[:, None]
            a = OpticalAssembly(
                c,
                [0, 0, 1],
                shell,
                c + np.array([[0, 0, 13.0]]),
                [0],
                [4, 4, 4, 0.24, 0.24, 0.09, 0.16],
                13,
                0.12,
                0.24,
            )
            pairs.append(
                (
                    a,
                    c + np.array([[0.0, 0.0, 14.0]]),
                    np.array([0, 0, 0, sign * 0.08, 0, 0, 0]),
                )
            )
        controls, report = bundle(pairs, [np.eye(2, 4)], [pts], curves, None)
        self.assertLess(abs(controls[0, 3] - controls[1, 3]), 0.025)
        self.assertGreater(report["fraction"], 0)
        before, after = np.array(report["front_center_px"])
        self.assertTrue(np.all(after <= before + 0.85))
