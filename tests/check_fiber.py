import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.fiber import follicles, grow, curl_layers, local_clumps


class FiberTests(unittest.TestCase):
    def test_bindings(self):
        v = np.eye(3)
        a, n, i, w = follicles(v, [[0, 1, 2]], v, 15, seed=31)
        np.testing.assert_allclose(a, w)
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1)
        self.assertFalse(i.any())

    def test_scales(self):
        roots = np.zeros((4, 3))
        lengths = np.array([4, 25, 108, 260])
        q, stats = grow(
            roots,
            [0, 0, 1],
            lambda p, t: [1, 0, 0],
            lengths,
            gravity=[0, -0.008, 0],
            persistence=8,
            steps=48,
        )
        np.testing.assert_allclose(q[:, 0], roots)
        self.assertTrue(np.all(np.diff(q[:, -1, 1] / lengths) < 0))
        self.assertLess(stats["max_strain"], 1e-9)

    def test_plane(self):
        def plane(p):
            p[:, 2] = 0
            return p, [0, 0, 1]

        q, _ = grow(
            [[0, 0, 0]],
            [0, 0, 1],
            lambda p, t: [1, 0, -1],
            8,
            project=plane,
            friction=0.5,
            clearance=0.05,
            steps=9,
        )
        np.testing.assert_array_equal(q[0, 0], 0)
        self.assertGreaterEqual(q[0, 1:, 2].min(), 0.05 - 1e-9)

    def test_packing(self):
        p = np.array([[-0.2, 0, 0], [0.2, 0, 0]])
        q, _ = grow(
            p, [0, 0, 1], lambda x, t: [0, 1, 0], 8, steps=12, pressure=0.2, cell=1
        )
        np.testing.assert_array_equal(q[:, 0], p)
        self.assertGreater(q[1, -1, 0] - q[0, -1, 0], 0.4)

    def test_strain_location(self):
        roots = np.array([[0.0, 0, 0], [0, 1, 0]])
        q, report = grow(
            roots,
            [0, 0, 1],
            lambda p, t: [1, 0, 0],
            2,
            steps=6,
            project=lambda p: (p * [1, 1, 0], [0, 0, 1]),
            clearance=[0, 0.5],
        )
        strain = np.abs(np.linalg.norm(np.diff(q, axis=1), axis=2) * 3 - 1)
        self.assertEqual(report["worst_fiber"], 1)
        self.assertAlmostEqual(strain[1, report["worst_segment"]], report["max_strain"])

    def test_local_clumps(self):
        p = np.zeros((1, 17, 3))
        p[0, :, 0] = np.arange(17)
        g = p + [0, 1, 0]
        result = local_clumps(p, g, radius=3)
        np.testing.assert_array_equal(result[:, 0], p[:, 0])
        self.assertGreater(result[0, 8, 1], 0)
        np.testing.assert_array_equal(result[:, :, 0], p[:, :, 0])
        np.testing.assert_array_equal(local_clumps(p, g[:, ::-1], radius=3), p)
        np.testing.assert_array_equal(local_clumps(p, g, radius=0.5), p)

    def test_local_switch(self):
        p = np.zeros((1, 17, 3))
        p[0, :, 0] = np.arange(17)
        g = np.repeat(p, 2, axis=0)
        g[0, :, 1] = np.linspace(0.2, 2, 17)
        g[1, :, 1] = np.linspace(-2, -0.2, 17)
        q = local_clumps(p, g, radius=4, windows=2)
        self.assertGreater(q[0, 4, 1], 0)
        self.assertLess(q[0, 12, 1], 0)

    def test_coherent_curl(self):
        p = np.zeros((2, 33, 3))
        p[:, :, 1] = np.arange(33)
        p[1, :, 0] = 0.001
        waves = [(10, 0.5, 4), (18, 1, 10)]
        q = curl_layers(p, waves, seed=2)
        np.testing.assert_array_equal(q, curl_layers(p, waves, seed=2))
        np.testing.assert_array_equal(q[:, 0], p[:, 0])
        np.testing.assert_array_equal(q[:, :, 1], p[:, :, 1])
        np.testing.assert_allclose((q - p)[0], (q - p)[1], atol=0.001)
        self.assertGreater(np.linalg.norm(q - p), 0.1)
        with self.assertRaises(ValueError):
            curl_layers(p, [(0, 1, 2)])

    def test_bad(self):
        for args in [dict(persistence=0), dict(pressure=1), dict(friction=2)]:
            with self.assertRaises(ValueError):
                grow([[0, 0, 0]], [0, 0, 1], lambda p, t: [0, 1, 0], 1, **args)


if __name__ == "__main__":
    unittest.main()
