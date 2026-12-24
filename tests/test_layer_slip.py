import unittest
import numpy as np
from operators.garment_support import articulated_loft, ring_proxies, limb_proxies
from operators.layer_slip import slip_layer, layered_modes, moving_contact, sweep
from operators.shell_contact import shell_clearance
from operators.guided_cloth import drape


class Sliding(unittest.TestCase):
    def setUp(self):
        self.d = np.zeros((8, 3, 3))
        self.d[1:, 1:, :] = [0.018, 0.004, -0.01]
        self.n = np.tile([0.0, 0, 1], (3, 1))
        self.e = np.array([[0, 1], [1, 2]])

    def test_sliding(self):
        a = slip_layer(self.d, self.n, self.e, mobility=[0, 1, 0], limit=0.003)
        np.testing.assert_allclose(a[:, [0, 2]], self.d[:, [0, 2]])
        np.testing.assert_allclose(a[:, :, 2], self.d[:, :, 2])
        self.assertLess(a[1, 1, 0], self.d[1, 1, 0])
        self.assertLessEqual(np.max(np.linalg.norm(a - self.d, axis=-1)), 0.00300001)

    def test_split(self):
        coeff = np.arange(8) / 7
        modes, stats = layered_modes({"reach": (self.d[1], coeff)}, self.n, self.e)
        predicted = sum(v[None] * w[:, None, None] for v, w in modes.values())
        np.testing.assert_allclose(
            predicted[:, :, 2], self.d[1, :, 2] * coeff[:, None], atol=1.0e-8
        )
        np.testing.assert_allclose(predicted[:, 0], 0, atol=1.0e-9)
        self.assertGreater(stats["fascia_slip"], 0)
        self.assertGreater(stats["skin_slip"], 0)
        self.assertLess(stats["compression_error"], 1e-7)

    def test_reject_invalid(self):
        for kw in [{"mobility": 1.1}, {"fps": 0}, {"limit": -1}]:
            with self.assertRaises(ValueError):
                slip_layer(self.d, self.n, self.e, **kw)

    def test_no_tunneling(self):
        c = [[0, 0, 0, 1]]
        x, w = sweep([[-2, 0, 0]], [[2, 0, 0]], c, c)
        np.testing.assert_allclose(x, [[-1, 0, 0]])
        self.assertAlmostEqual(w[0], 3)
        x, w = sweep([[0, 0, 0]], [[0, 0, 0]], [[-2, 0, 0, 1]], [[2, 0, 0, 1]])
        np.testing.assert_allclose(x, [[3, 0, 0]])

    def test_release(self):
        c = [[0, 0, 0, 1]]
        x, w = sweep([[1, 0, 0]], [[2, 0, 0]], c, c)
        self.assertEqual(w[0], 0)
        np.testing.assert_allclose(x, [[2, 0, 0]])

    def test_friction(self):
        c = [[0, 0, 0, 1]]
        x, _ = sweep([[1, 0, 0]], [[0.9, 0.1, 0]], c, c, friction=0.4)
        np.testing.assert_allclose(x, [[1, 0.06, 0]])

    def test_crossing_grid(self):
        a, b = np.mgrid[-0.025:0.025:3j, -0.025:0.025:3j]
        grid = np.tile(np.stack([a, b, np.ones_like(a)], -1), (2, 1, 1, 1))
        cb = moving_contact([[[0, 0, 0.6, 0.1]], [[0, 0, 1.4, 0.1]]])
        x = drape(grid, 0, steps=1, swept_contact=cb, gravity=(0, 0, 0))
        self.assertGreater(x[-1, 1, 1, 2], 1.49)
        self.assertGreater(cb.active, 0)
        with self.assertRaises(ValueError):
            drape(grid, 1, steps=1, swept_contact=cb)

    def test_root_not_extrapolated(self):
        p = np.array(
            [
                [[0.0, 0, 1], [0.09, 0, 0.76], [0.09, -0.2, 0.77]],
                [[0.0, 0, 1], [-0.09, -0.18, 0.92], [0.0, -0.39, 0.95]],
            ]
        )
        x = np.tile([1, 0, 0], (2, 1))
        c, m, lateral = articulated_loft(
            p, x, np.tile([0, -1, 0], (2, 1)), np.linspace(0, 1, 31)
        )
        np.testing.assert_allclose(c[:, 0], p[:, 0] - 0.085 * x)
        self.assertLessEqual(c[:, :, 2].max(), 1.000001)
        np.testing.assert_allclose((m * lateral).sum(-1), 0, atol=1e-8)
        np.testing.assert_allclose(np.linalg.norm(lateral, axis=-1), 1, atol=1e-8)

    def test_collar_release(self):
        from operators.shell_contact import section_envelope

        h = np.tile([[0.0], [0.01], [0.02]], (1, 16))
        frames = iter([[[0, -r, 0.01]] for r in [0.04, 0.074, 0.04]])
        q = section_envelope(
            frames, [0, 0], h, 0.05, gap=0.006, bandwidth=0.003, persistence=0.5
        )
        np.testing.assert_allclose(q[:, 1, 0], [0.05, 0.08, 0.065])

    def test_initial_overlap(self):
        frames = np.ones((2, 2, 2, 3))
        collider = moving_contact([[[1, 1, 0.95, 0.1]]] * 2, gap=0.01)
        cloth = drape(frames, 0, swept_contact=collider)
        np.testing.assert_allclose(cloth[0, :, :, 2], 1.06)
        with self.assertRaises(ValueError):
            drape(frames, 1, swept_contact=collider)

    def test_shell(self):
        t = np.arange(32) * np.pi / 16
        ring = np.stack([np.cos(t), np.sin(t), t * 0], axis=1)
        g = ring[None, :, None, :] + np.array([[0, 0, 0], [0, 0, 0.1], [0, 0, 0.2]])
        out = shell_clearance(g, [np.array([[1.11, 0, 0.1]])], gap=0.02)
        self.assertAlmostEqual(out[0, 0, 1, 0], 1.13)
        np.testing.assert_allclose(out[:, :, :, 2], g[:, :, :, 2])
        np.testing.assert_allclose(out[:, 16], g[:, 16])
        balls = ring_proxies(g.transpose(0, 2, 1, 3), stride=3)
        np.testing.assert_allclose(balls[0], [[0, 0, 0, 1], [0, 0, 0.2, 1]], atol=1e-8)
        limb = limb_proxies(
            g.reshape(1, -1, 3), [[0, 0, 0]], [[0, 0, 0.2]], [0.5], [0.95]
        )
        self.assertAlmostEqual(limb[0, 0, -1], 1)
