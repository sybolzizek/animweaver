import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from operators.mocap import anchor, locomotion_features, match, windows, read_bvh


class TestMoCap(unittest.TestCase):
    def test_contact(self):
        path = np.array([[1.0, 0.0, 1.0], [2.0, 0.0, 1.0], [3.0, 0.0, 1.0]])
        fixed = anchor(path, np.zeros((3, 2, 3)), np.ones(3, bool))
        np.testing.assert_allclose(fixed, np.tile(path[1], (3, 1)))
        np.testing.assert_array_equal(windows([True, False, True]), [[0, 1], [2, 3]])

    def test_turn_invariance(self):
        r = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
        root = np.zeros((24, 3))
        root[:, 1] = np.linspace(0, 1, 24) ** 2

        def rows(R, d):
            return locomotion_features(
                dict(
                    root=root @ R.T + d,
                    rotation=np.tile(R, (24, 1, 1)),
                    feet=(root[:, None] + np.array([[-0.1, 0, 0], [0.1, 0, 0]])) @ R.T
                    + d,
                    active=np.tile([True, False], (24, 1)),
                    fps=24,
                )
            )

        a = rows(np.eye(3), 0)
        b = rows(r, [2, 3, 0])
        for k in a:
            np.testing.assert_allclose(a[k], b[k], atol=1e-8)
        q = {k: v[4] for k, v in b.items()}
        self.assertEqual(match(a, **q), 4)
        q["contact"] = [False, True]
        with self.assertRaises(ValueError):
            match(a, **q)

    def test_first_pose_and_euler_wrap(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "test.bvh"
            path.write_text("""HIERARCHY
ROOT Hips
{
 OFFSET 0 0 0
 CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
 End Site
 {
 OFFSET 1 0 0
 }
}
MOTION
Frames: 3
Frame Time: .0416667
0 0 0 0 0 0
0 1 0 179 0 0
0 1 0 -179 0 0
""")
            p, r = read_bvh(path)
            self.assertEqual(len(p["Hips"]), 2)
            self.assertTrue(np.all(p["HipsEnd"][:, 0] < -0.999))


class TestOpenTake(unittest.TestCase):
    def test_no_phantom_braking(self):
        from operators.effort import inertial_loads

        xyz = np.zeros((36, 1, 3))
        xyz[:, 0, 0] = np.arange(36) * 0.07
        _, _, force = inertial_loads(xyz, np.array([70.0]), 24, moving_edges=True)
        np.testing.assert_allclose(force[:, :2], 0, atol=1e-8)
        np.testing.assert_allclose(force[:, 2], 686.7)

    def test_flat_heading(self):
        from operators.mocap import planted_heading

        yaw = np.radians([177, 179, -179, -178, -170, -165, -160])
        held = planted_heading(yaw, [False, True, True, True, False, False, False])
        np.testing.assert_allclose(held[1:4], np.radians(181))
        self.assertLess(abs(np.diff(held)).max(), 0.25)
