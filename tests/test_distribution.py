import unittest
import numpy as np
from operators.distribution import scatter, directions, trace, branch


class DistributionTest(unittest.TestCase):
    def test_surface(self):
        v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [4, 0, 0]])
        f = np.array([[0, 1, 2], [0, 3, 2]])
        p, i, w = scatter(v, f, 10000)
        self.assertAlmostEqual(i.mean(), 0.8, delta=0.02)
        np.testing.assert_allclose(p, (v[f[i]] * w[:, :, None]).sum(1))
        np.testing.assert_array_equal(p, scatter(v, f, 10000)[0])
        self.assertFalse(scatter(v, f, 20, [1, 0])[1].any())
        with self.assertRaises(ValueError):
            scatter(v, f, 20, 0)

    def test_flow(self):
        field = directions([[0], [1]], [[1, 0, 0], [0, 1, 0]], 0.25)
        np.testing.assert_allclose(field([[0.5]]), [[2**-0.5, 2**-0.5, 0]])
        p = trace([[1, 0, 0]], lambda q, t: q[:, [1, 0, 2]] * [-1, 1, 0], np.pi / 2, 64)
        np.testing.assert_allclose(p[0, -1], [0, 1, 0], atol=0.0001)
        a, i = branch(p, 3, 0.1, twist=1)
        b, j = branch(a, 4, 0.01, wave=0.3, envelope=np.linspace(1, 0, 65))
        np.testing.assert_allclose(b[:, -1], a[j, -1])
        self.assertEqual(i[j].shape, (12,))
        self.assertTrue(np.isfinite(b).all())

    def test_coverage(self):
        from operators.distribution import coverage

        lines = [[[0, 0, 0], [2, 0, 0]], [[4, 0, 0], [4, 0, 0]]]
        np.testing.assert_allclose(
            coverage([[1, 0, 0], [1, 1, 0], [4, 0, 0], [3, 0, 0]], lines, [0.5, 0.25]),
            [-0.5, 0.5, -0.25, 0.5],
        )

    def test_layers(self):
        from operators.distribution import multiscale

        v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [4, 0, 0]])
        f = [[0, 1, 2], [0, 3, 2]]
        layers = list(multiscale(v, f, [(50, 1), (12, [1, 0])]))
        self.assertEqual(layers[0][1].sum(), 40)
        self.assertFalse(layers[1][1].any())
        np.testing.assert_array_equal(
            layers[0][0], next(multiscale(v, f, [(50, 1)]))[0]
        )

    def test_band(self):
        from operators.distribution import constrain

        p = np.array([[[0, 0, -3], [1, 0, -2], [2, 0, 4]]])

        def plane(q):
            return q[:, 2], np.broadcast_to([0, 0, 1], q.shape)

        np.testing.assert_allclose(constrain(p, plane, 0, 2)[0, :, 2], [-3, 0, 2])
        with self.assertRaises(ValueError):
            constrain(p, plane, 2, 1)

    def test_interaction(self):
        from operators.distribution import interact

        p = np.array([[[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0]]])
        q = interact(p, 2, 3)
        np.testing.assert_array_equal(q[:, 0], p[:, 0])
        self.assertGreater(q[1, 1, 0] - q[0, 1, 0], 1)
        self.assertLess(interact(p, 0.5, 2)[1, 1, 0], 1)
        np.testing.assert_allclose(interact(p, 0.1, 0.2), p)

    def test_clump(self):
        from operators.distribution import clump

        paths = np.array([[[1, 0, 0], [1, 1, 0], [1, 2, 0]]])
        guides = paths + 2
        q = clump(paths, guides, [0], [1, 0.5, 1])
        np.testing.assert_allclose(q, paths + np.arange(3)[None, :, None])
        with self.assertRaises(ValueError):
            clump(paths, guides, [-1], 1)

    def test_perturb(self):
        from operators.distribution import perturb

        p = np.zeros((2, 17, 3))
        p[:, :, 2] = np.arange(17)
        q = perturb(p, [0.1, 0], [1, 3], axis=[1, 0, 0])
        np.testing.assert_array_equal(q[:, 0], p[:, 0])
        np.testing.assert_array_equal(q[:, :, 1:], p[:, :, 1:])
        np.testing.assert_array_equal(q, perturb(p, [0.1, 0], [1, 3], axis=[1, 0, 0]))
        self.assertGreater(np.abs(q[:, :, 0]).max(), 0)

    def test_sheet(self):
        from operators.freeform import sheet

        u, v = np.mgrid[0:1:4j, 0:1:5j]
        p, f, uv = sheet(np.stack([u, v, u * v], -1))
        np.testing.assert_allclose(p[:, :2], uv)
        self.assertEqual(f.shape, (12, 4))
        self.assertTrue(
            np.all(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 3]] - p[f[:, 0]])[:, 2] > 0)
        )
        with self.assertRaises(ValueError):
            sheet(p)

    def test_profile(self):
        from operators.freeform import profile

        rows = [[0, 1, 4], [0.1, 2, 4], [1, 3, 2], [3, 1, 1]]
        values = profile(rows, np.linspace(-1, 4, 501))
        self.assertTrue(np.all(np.diff(values[:, 1]) <= 1e-12))
        self.assertLessEqual(values[:, 0].max(), 3)
        np.testing.assert_allclose(profile(rows, 0.1), [2, 4])
        with self.assertRaises(ValueError):
            profile(rows[::-1], 0)

    def test_surface_details(self):
        from operators.freeform import offset_sheet, sample_sheet, pleat

        u, v = np.mgrid[0:1:5j, 0:1:7j]
        g = np.stack([u, v, 0 * u], -1)
        q = offset_sheet(g, 0.03)
        np.testing.assert_allclose(
            sample_sheet(q, [[0.15, 0.44], [1, 1]]), [[0.15, 0.44, 0.03], [1, 1, 0.03]]
        )
        np.testing.assert_allclose(pleat(g, np.pi / 2, 0.03, 0), q)
        with self.assertRaises(ValueError):
            sample_sheet(g, [0, 1.01])
        with self.assertRaises(ValueError):
            offset_sheet(g * 0, 0.01)

    def test_layer_order(self):
        from operators.freeform import separate_layers

        p = np.zeros((3, 2, 3))
        p[1, :, 2] = [-1, 2]
        q = separate_layers(p, [0, 0, 3], 0.1)
        np.testing.assert_allclose(q[:, :, 2], [[0, 0], [0.1, 2], [0.2, 2.1]])
        np.testing.assert_allclose(p[1, :, 2], [-1, 2])
        with self.assertRaises(ValueError):
            separate_layers(p, [0, 0, 1], -0.1)
