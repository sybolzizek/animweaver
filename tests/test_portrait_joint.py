import os
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from operators.portrait_run.eye_pass import CURVES, assembly_fit, lid_ids
from operators.portrait_run.surface_pass import normal_rows
from operators.surface_edit.graph_fit import local_guard

LAB = Path(os.environ["ANIMWEAVER_LAB"]) if "ANIMWEAVER_LAB" in os.environ else Path(__file__).resolve().parents[3] / "experiments/flame-lab"


class SurfaceRegressions(unittest.TestCase):
    def test_rotated_surface(self):
        p = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        f = np.array([[0, 1, 2]])
        q = p.copy()
        q[2] = [0, 0.17, np.sqrt(1 - 0.17**2)]
        with self.assertRaises(ValueError):
            local_guard(p, f, q, q, area=0.2)
        saved, _ = local_guard(
            p, f, q, q, area=0.2, projected_area=False, min_normal_dot=0.12
        )
        np.testing.assert_allclose(q, saved)

    def test_normal_descent(self):
        p = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        field = SimpleNamespace(
            normal=np.tile([0.2, 0, np.sqrt(0.96)], (3, 1)), weight=np.ones(3)
        )
        block = normal_rows(p, np.array([[0, 1, 2]]), field)
        q = p + 0.1 * (block.matrix.T @ block.target).reshape(-1, 3)
        n = np.cross(q[1] - q[0], q[2] - q[0])
        self.assertGreater(n @ field.normal[0] / np.linalg.norm(n), field.normal[0, 2])


@unittest.skipUnless((LAB / "flame.bin").exists(), "FLAME not installed")
class OpticalRegressions(unittest.TestCase):
    def test_optics_are_actually_movable(self):
        spec = importlib.util.spec_from_file_location("flame_model", LAB / "model.py")
        model = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(model)
        p = model.V
        cams = [np.array([[2.0, 0.0, 0.0, 300.0], [0.0, -2.0, 0.0, 300.0]])]
        xy = np.zeros((478, 2))
        for sign, start in [(1, 3931), (-1, 4477)]:
            top, bot = lid_ids(p, sign)
            self.assertEqual(len(np.unique(np.r_[top, bot])), 21)
            up, down, iris = CURVES[sign]
            for ring, ids in [(top, up), (bot, down)]:
                xy[ids] = p[
                    ring[np.round(np.linspace(0, len(ring) - 1, len(ids))).astype(int)],
                    :2,
                ] * [2, -2] + [300, 298]
            g = p[start : start + 546]
            center = (g.min(0) + g.max(0)) / 2
            xy[iris : iris + 5] = (
                center[:2] * [2, -2]
                + [303, 299]
                + np.array([[0, 0], [11, 0], [0, 11], [-11, 0], [0, -11]])
            )
        q, data, report = assembly_fit(p, model.F, p, cams, [xy], initial=p)
        for i, sign in enumerate([1, -1]):
            ring = data["lid_rings"][i]
            globe = slice(3931 + 546 * i, 4477 + 546 * i)
            self.assertGreater(np.linalg.norm(q[globe] - p[globe]), 0.1)
            self.assertGreater(np.linalg.norm(q[ring] - p[ring]), 0.1)
            before, after = report[str(sign)]["before_after_px"][0]
            self.assertLess(after, before)
            self.assertGreater(report[str(sign)]["attempts"][-1]["fraction"], 0.0)
        self.assertTrue(np.isfinite(data["eye_caps"]).all())
        from operators.portrait_run.finish_fit import optics_from_trace

        recovered = optics_from_trace(p, q, {"eyes": report}, p)
        for key in ("eye_centers", "eye_coords", "eye_caps", "lid_rings"):
            np.testing.assert_allclose(recovered[key], data[key], rtol=0, atol=1e-7)
        damaged = q.copy()
        damaged[3931, 0] += 1.0
        with self.assertRaises(AssertionError):
            optics_from_trace(p, damaged, {"eyes": report}, p)
