import unittest
import numpy as np
from operators.muscle_volume import section_response, skin_response, joint_clearance


class TestMuscleVolume(unittest.TestCase):
    def setUp(self):
        u, v = np.mgrid[0:1:21j, 0 : 2 * np.pi : 15j]
        self.points = np.stack([u, 0.1 * np.sin(v), 0.1 * np.cos(v)], -1).reshape(-1, 3)
        self.weights = np.stack([1 - u, u], -1).reshape(-1, 2)
        self.m = np.tile(np.eye(4), (3, 2, 1, 1))

    def test_joint_clearance(self):
        a = self.m[:, 0].copy()
        b = a.copy()
        a[:, 1, 3] = b[:, 1, 3] = [0, 0.05, 0.6]
        b[:, 0, 3] = [0.01, 0.04, 0.03]
        np.testing.assert_allclose(
            joint_clearance([[0, 0, 0]], [[0, 0, 0]], a, b), [0.01, 0.04, 0.03]
        )
        b[0, 0, 0] = 2
        with self.assertRaises(ValueError):
            joint_clearance([[0, 0, 0]], [[0, 0, 0]], a, b)

    def test_rigid(self):
        self.m[1, :, 0, 3] = 1
        self.m[2, :, :2, :2] = [[0, -1], [1, 0]]
        d, t, length = section_response(self.points, self.weights, self.m)
        np.testing.assert_allclose(t, 0, atol=1e-10)

    def test_section(self):
        self.m[1, 1, 0, 3] = -0.2
        self.m[2, 1, 0, 3] = 0.2
        d, t, length = section_response(
            self.points, self.weights, self.m, axis=[1, 0, 0]
        )
        np.testing.assert_allclose(length / length[0], [1, 0.8, 1.2])
        np.testing.assert_allclose((1 + t) ** 2 * length, length[0])
        np.testing.assert_allclose(d[:, 0], 0, atol=1.0e-9)
        np.testing.assert_allclose(d[self.points[:, 0] == 1], 0, atol=1.0e-9)

    def test_support(self):
        skin = np.array([[0, 0, 1], [0, 0, 0]])
        normal = np.array([[0, 0, 1], [0, 1, 0]])
        sample = skin[:1], np.array([[1, 0, 0.1]]), np.ones(3)
        modes = skin_response(skin, normal, {"a": sample, "b": sample})
        np.testing.assert_allclose(
            modes["a"][0] + modes["b"][0], [[0, 0, 0.1], [0, 0, 0]]
        )

    def test_invalid(self):
        for pts, w in [
            (self.points, self.weights * 2),
            (self.points * 0, self.weights),
        ]:
            with self.assertRaises(ValueError):
                section_response(pts, w, self.m)
