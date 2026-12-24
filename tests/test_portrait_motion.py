import os
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse as sp

from operators.portrait_run.outline_audit import lateral
from operators.portrait_run.profile_rays import ProfileRays, outer_crossings
from operators.portrait_run.solve import constrained_step
from operators.surface_edit.quality import inspect_surface


class ProfileSolve(unittest.TestCase):
    def test_nearest_edge_changes(self):
        a = np.array([[1.0, 0.0], [2.0, 2.0], [3.0, 0.0], [4.0, 2.0]])
        e = np.array([[0, 1], [2, 3]])
        for depth in (4.0, 0.0):
            a[3, 0] = depth
            _, pair, t, d = outer_crossings(a, e, np.array([1.5]))
            self.assertAlmostEqual(t[0], 0.75)
            self.assertEqual(pair[0, 0], 2 if depth else 0)
            self.assertAlmostEqual(d[0], 3.75 if depth else 1.75)

    def test_horizontal_under_chin_reachable(self):
        p = np.array(
            [[0, -90, 55], [0, -90, 12], [0, -145, 0], [0, -50, 55], [0, -50, 12]],
            float,
        )
        f = np.array([[0, 1, 3], [1, 3, 4], [1, 2, 4]])
        c = lateral(p, f)
        self.assertGreater(((abs(c[:, 1] - 90) < 0.01) & (c[:, 0] < -20)).sum(), 100)
        rays = ProfileRays(p[[3, 0, 1, 2, 4]][:, [2, 1]], np.zeros(4), f)
        q = p.copy()
        q[1, 1] -= 6
        J, res, w = rays.system(p, p)
        np.testing.assert_allclose(res[w > 0].max(), 0, atol=1.5)
        J, res, w = rays.system(q, q)
        self.assertGreater(np.linalg.norm(J[:, 4].toarray()), 0.0)
        self.assertGreater((J.T @ (res * w))[4], 0.0)

    def test_local_repair(self):
        p = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 0, 0], [6, 0, 0], [5, 1, 0]], float
        )
        f = np.array([[0, 1, 2], [3, 4, 5]])
        v = np.zeros_like(p)
        v[1, 0] = -2.0
        v[3:, 1] = 1.0
        delta, count = constrained_step(p, f, sp.eye(p.size), v.ravel())
        self.assertGreater(count, 0)
        self.assertTrue(inspect_surface(p, p + delta, f)["within_bounds"])
        np.testing.assert_allclose(delta[3:], v[3:])


LAB = Path(os.environ["ANIMWEAVER_LAB"]) if "ANIMWEAVER_LAB" in os.environ else Path(__file__).resolve().parents[3] / "experiments/flame-lab"


@unittest.skipUnless((LAB / "flame.bin").exists(), "Local FLAME lab unavailable")
class Kinematics(unittest.TestCase):
    def test_descendants_inherit_neck(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("lab_pose", LAB / "model.py")
        model = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(model)
        beta = np.zeros(50)
        rest = model.pose(beta)
        np.testing.assert_allclose(rest, model.V, atol=1e-6)
        angles = np.array([0.17, 0.34, -0.05])
        q = model.pose(beta, jaw=0.15, eyes=0.12, neck=angles)
        base = model.pose(beta, jaw=0.15, eyes=0.12)
        pivot = (model.J @ rest)[1]
        expected = (base[3931:] - pivot) @ model.Rotation.from_rotvec(
            angles
        ).as_matrix().T + pivot
        np.testing.assert_allclose(q[3931:], expected, atol=0.25)
        with self.assertRaises(ValueError):
            model.pose(beta, neck=[0.0, 0.0])
