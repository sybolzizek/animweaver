import unittest
import numpy as np
from operators.portrait_run.semantic_support import fuse
from operators.portrait_run.profile_rays import ProfileRays
from operators.portrait_run.solve import camera
from operators.portrait_run.transfer_audit import drift, side_errors


class SupportTests(unittest.TestCase):
    def test_rigid_translation_is_not_a_local_spike(self):
        p = np.eye(3)
        f = np.array([[0, 1, 2]])
        self.assertEqual(drift(p, p + 2, f)["local_peak_mm"], 0)
        q = p.copy()
        q[0, 0] += 5
        self.assertEqual(drift(p, q, f)["local_peak_mm"], 5)

    def test_profile_rows_use_one_camera_and_one_domain(self):
        rgb = np.zeros((60, 60, 3), np.uint8)
        rgb[10:40, 15:45] = 255
        lb = np.zeros((60, 60, 19))
        lb[10:40, 15:45, 1] = 1.0
        v = np.array([[15.0, 10, 0], [15, 40, 0], [45, 40, 0], [45, 10, 0]])
        f = np.array([[0, 1, 2], [0, 2, 3]])
        res = side_errors([v + [3, 0, 0], v], f, np.eye(2, 4), rgb, lb)
        self.assertEqual(res["face"]["rows"], 30)
        np.testing.assert_allclose(res["face"]["mae_px"], [3, 0])
        self.assertIsNone(res["nose"]["mae_px"])

    def test_cam_ignores_hidden_samples(self):
        p = np.random.default_rng(1).normal(size=(468, 3)) * 15
        xy = np.zeros((478, 2))
        xy[:468] = p[:, :2] * [2, -2] + [150, 120]
        xy[[468, 473]] = [150, 76]
        xy[152, 1] = 292
        w = np.ones(478)
        w[[3, 152]] = 0
        xy[3] = [0, 1000]
        np.testing.assert_allclose(
            camera(p, xy, False, w), [[2, 0, 0, 150], [0, -2, 0, 120]], atol=1e-5
        )

    def test_visible_spans_and_hidden_eye(self):
        q = np.full((478, 2), 50.0)
        q[152, 1] = 158
        q[133, 0], q[33, 0] = 30, 60
        q[159] = [42, 47]
        q[158] = [32, 47]
        labels = np.ones((165, 110), int)
        labels[45:53, 35:56] = 4
        labels[:, :35] = 13
        fused, conf, report = fuse(q, np.eye(19)[labels])
        self.assertEqual(conf[133], 0.03)
        self.assertLess(fused[159, 1], 47)
        self.assertEqual(fused[158, 1], 47)
        self.assertEqual(q[159, 1], 47)
        self.assertGreater(report["accepted"]["lid"], 0)

    def test_hidden_contour_cannot_drive_secondary_rows(self):
        p = np.array(
            [[0, -90, 55], [0, -90, 12], [0, -145, 0], [0, 70, 55], [0, 70, 12]], float
        )
        f = np.array([[0, 1, 3], [1, 3, 4], [1, 2, 4]])
        contour = p[[3, 0, 1, 2, 4]][:, [2, 1]]
        for visible in (0.0, 1.0):
            rays = ProfileRays(
                contour,
                np.zeros(4),
                f,
                support=lambda xy, n: np.full(len(xy), visible),
                features=True,
            )
            J, b, w = rays.system(p, p)
            self.assertEqual(J.shape, (len(b), p.size))
            self.assertEqual(bool(w.any()), bool(visible))
            self.assertEqual(rays.counts["curvature"] > 0, bool(visible))
