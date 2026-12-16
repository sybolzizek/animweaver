import unittest

import numpy as np

from operators.portrait_run.bake import iris_tone, support
from operators.portrait_run.outline_audit import measure
from operators.portrait_run.solve import camera, refine


class OutlineAudit(unittest.TestCase):
    def test_tangent_angle_and_horizontal_shift(self):
        x = np.linspace(0, 40, 201)
        y = np.linspace(0, 35, 176)
        c = np.vstack(
            ([[0, 76]], np.c_[x, 88 + x * 0.10], np.c_[40 + y * 0.25, 92 + y])
        )
        expected = 90 + np.degrees(np.arctan(0.10) + np.arctan(0.25))
        for shift in (-52.0, 0.0, 18.0):
            self.assertAlmostEqual(measure(c + [shift, 0])["angle"], expected)

    def test_no_neck(self):
        with self.assertRaises(ValueError):
            measure(np.array([[0.0, 77.0], [22.0, 85.0]]))


class SurfaceSupport(unittest.TestCase):
    def test_cheek_transition(self):
        z = np.arange(-40.0, 70.0, 0.1)
        s = support(0, z)
        self.assertEqual(s.min(), 0)
        self.assertEqual(s.max(), 1)
        self.assertTrue(np.all((np.diff(s) >= 0) & (np.diff(s) < 0.003)))
        for y in (-89, 75):
            self.assertLess(abs(support(y + 0.01, 40) - support(y - 0.01, 40)), 0.002)

    def test_iris_pigment(self):
        lm = np.full((478, 2), 24.0)
        rgb = np.full((48, 48, 3), [110, 75, 50], dtype=np.uint8)
        self.assertIsNone(iris_tone(rgb, lm))
        lm[469:473] += np.array([[10, 0], [-10, 0], [0, 10], [0, -10]])
        rgb[22:25, 30:32] = 255
        np.testing.assert_allclose(
            iris_tone(rgb, lm), (np.array([110, 75, 50]) / 255) ** 2.2
        )


class Projection(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.p = rng.uniform([-45, -50, 10], [45, 55, 65], (478, 3))
        self.p[[468, 473, 152, 1]] = [
            [-32, 22, 46],
            [32, 22, 46],
            [0, -86, 50],
            [0, 0, 70],
        ]

    def test_pose(self):
        for angle in [0, -0.74, 0.63]:
            c, s = np.cos(angle), np.sin(angle)
            target = self.p @ np.array([[c, 0, s], [0, -1, 0]]).T * 2.6 + [350, 366]
            m = camera(self.p[:468], target, angle != 0)
            np.testing.assert_allclose(self.p @ m[:, :3].T + m[:, 3], target, atol=1e-5)

    def test_solver_protects_disconnected_globes(self):
        ids = np.tile(np.arange(468)[:, None], (1, 3))
        bary = np.ones_like(ids, dtype=float) / 3
        f = np.arange(468).reshape(-1, 3)
        target = self.p[:, :2] * [2.1, -2.1] + [330, 383]
        target[10, 0] += 1.25
        result, cams, steps = refine(self.p, f, ids, bary, [target], 468)
        np.testing.assert_array_equal(self.p[468:], result[468:])
        self.assertGreater(result[10, 0], self.p[10, 0])
        self.assertTrue(np.isfinite(cams).all())
        self.assertGreater(steps[-1]["gain"], 0.0)

    def test_inverted_face(self):
        with self.assertRaises(ValueError):
            camera(self.p[:468], self.p[:, :2], False)
