import unittest
import numpy as np
from operators.moving_panels import (
    ring_clearance,
    floor_contact,
    joint_tube,
    check_anchors,
)
from operators.soft_motion import (
    activation,
    glide,
    lag,
    skin,
    reshape_section,
    fiber,
    shortening_field,
)


class SoftMotion(unittest.TestCase):
    def test_glide(self):
        r = np.array([0.2, 0.12, 0.28])
        p = np.array([0.14, 0.06, 0.04])
        d = glide(p, np.zeros(3), r, [[0, 0, 0], [0, -0.031, 0.01]])
        np.testing.assert_allclose(d[0], 0)
        np.testing.assert_allclose(
            np.linalg.norm((p + d) / r, axis=1), np.linalg.norm(p / r)
        )
        self.assertLess(d[1, 1], 0)
        with self.assertRaises(ValueError):
            glide(p, p, r, [1, 2, 3])

    def test_fibers(self):
        a = [0, 0, 0]
        c = [0, 0, 1]
        n = [1, 0, 0]
        pts = [[0.05, 0, 0], [0.05, 0, 0.5], [0.05, 0, 1]]
        f = fiber(pts, a, c, n, width=0.1, height=0.02, depth=0.1)
        np.testing.assert_allclose(f[:, 0], [0, 0.02, 0], atol=1e-9)
        self.assertGreater(
            shortening_field(pts, a, c, n, radius=0.1, amount=0.01)[1, 0], 0
        )
        self.assertAlmostEqual(activation(a, [0, 0, 0.9], 1, shortening=0.2), 0.5)

    def test_overshoot(self):
        x = np.array([0] + [1] * 48)
        y = lag(x)
        self.assertTrue(y[0] == 0 and 0 < y[1] < 1)
        self.assertAlmostEqual(y[-1], 1, places=6)

    def test_jaw(self):
        p = np.array([[1, 0, 0], [0, 1, 1]])
        r = reshape_section(
            p, [[0, 0, 0, 2, 3], [1, 0, 0, 1, 2]], fade=(0, 1), source_center=[0, 0]
        )
        np.testing.assert_allclose(r, [[2, 0, 0], [0, 1, 1]])
        q = ring_clearance(
            [[0, -0.08, 0], [0, -0.15, 0.15]],
            [0, 0],
            np.zeros(16),
            0.05,
            gap=0.01,
            bandwidth=0.012,
        )
        self.assertAlmostEqual(q[0], 0.09)
        self.assertGreater(q[-1], 0.05)

    def test_layers(self):
        m = np.stack([np.eye(4)] * 2)
        m[1, 0, 3] = 2
        p = np.array([[0, 0, -0.1], [0, 0, 0.2]])
        np.testing.assert_allclose(
            skin(p, m, [[0.5, 0.5], [1, 0]]), [[1, 0, -0.1], [0, 0, 0.2]]
        )
        np.testing.assert_allclose(floor_contact(p), [[0, 0, 0], [0, 0, 0.2]])

    def test_moving_ring(self):
        a = np.arange(12) * np.pi / 6
        p = np.stack(
            [
                np.column_stack([np.sin(a), np.cos(a), np.full(12, z)])
                for z in [0, 0.5, 1.0]
            ]
        )
        m = np.tile(np.eye(4), (2, 2, 1, 1))
        m[1, 1, :2, :2] = [[0, 1], [-1, 0]]
        m[1, 1, 0, 3] = 0.23
        q = joint_tube(p, m, [0, 1])
        np.testing.assert_allclose(
            np.linalg.norm(q - q.mean(2, keepdims=True), axis=-1), 1.0
        )
        targets = np.array([[[0, 0, 0], [0, 0, 1]], [[0, 0, 0], [0.23, 0, 1]]])
        self.assertFalse(
            check_anchors(
                q.reshape(2, -1, 3), [range(12), range(24, 36)], targets, 0.001
            )["failures"]
        )
        self.assertEqual(
            check_anchors(
                np.stack([p, p]).reshape(2, -1, 3),
                [range(12), range(24, 36)],
                targets,
                0.001,
            )["failures"],
            [[1, 1]],
        )
        m[1, 1, :2, :2] = -np.eye(2)
        with self.assertRaises(ValueError):
            joint_tube(p, m, [0, 1])
