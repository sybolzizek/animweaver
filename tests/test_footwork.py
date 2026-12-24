import unittest
from importlib.util import find_spec
import numpy as np

from operators.footwork import phases, roll, support, insert_arch, sole_audit
from operators.stance import balance_fk


class TestFootwork(unittest.TestCase):
    def test_contact_runs_and_fades(self):
        x = np.zeros((12, 3))
        x[3:9, 2] = 0.07
        x[5:7, 2] = 0.0
        on, target, weight = phases(x, 30)
        self.assertEqual(np.flatnonzero(on).tolist(), [0, 1, 2, 9, 10, 11])
        np.testing.assert_allclose(weight[2:6], [1, 20 / 27, 7 / 27, 0])
        self.assertTrue((target[on, 2] == 0).all())
        x[:, 0] = np.arange(12) * 0.02
        self.assertFalse(phases(x, 30)[0].any())
        self.assertFalse(phases(np.ones((10, 3)), 30, ground=0)[0].any())

    def test_arch_preserves_weight(self):
        p = np.array([[0, 0, 0], [0, 1, 0], [0, 2, 0.0]])
        b = {"f": (None, p[0], p[1]), "t": ("f", p[2], p[2])}
        w = {"f": np.array([1.0, 1.0, 0.5]), "t": np.array([0.0, 0.0, 0.5])}
        insert_arch(p, b, w, "f", "a", ["t"])
        self.assertEqual(b["t"][0], "a")
        np.testing.assert_allclose(w["a"], [0, 0.5, 0.5])
        np.testing.assert_allclose(sum(w.values()), 1.0)
        with self.assertRaises(ValueError):
            insert_arch(p, b, w, "f", "a", ["t"])

    def test_heel_and_toe_pivots(self):
        flat = np.tile([0, 0, 0.06], (4, 1))
        j = [[0, 0, 0.06], [0, -0.06, 0.035], [0, -0.13, 0.03]]
        p = [[0, 0.03, 0], [0, -0.1, 0], [0, -0.16, 0]]

        def rx(a):
            c, s = np.cos(a), np.sin(a)
            return [[1, 0, 0], [0, c, -s], [0, s, c]]

        r = [[rx(-0.2)] * 3, [rx(0)] * 3, [rx(0.68), rx(0.6), rx(0)], [rx(0.4)] * 3]
        ankle, points = roll(flat, j, p, r, [0, 0, 0, 0.06])
        np.testing.assert_allclose(points[:, :, 2].min(1), [0, 0, 0, 0.06], atol=1e-9)
        np.testing.assert_allclose(points[0, 0], p[0], atol=1e-9)
        np.testing.assert_allclose(points[2, 2], p[2], atol=1e-9)
        self.assertGreater(ankle[2, 2], 0.1)
        with self.assertRaises(ValueError):
            roll(flat, j, p, r, -1)

    def test_skin_audit_resets_on_lift(self):
        x = np.zeros((5, 1, 3))
        x[:, 0, 0] = [0, 0.001, 0.7, 1, 1.002]
        x[1, 0, 2] = -0.004
        r = sole_audit(x, [[True]], [[1], [1], [0], [1], [1]])
        self.assertEqual(r["penetration"], 0.004)
        np.testing.assert_allclose([a["slide"] for a in r["runs"]], [0.001, 0.002])

    @unittest.skipUnless(find_spec("scipy"), "optional scipy")
    def test_load_and_drive(self):
        p = np.zeros((61, 2, 3, 3))
        p[:, 0, :, 0] = 0.1
        p[:, 1, :, 0] = -0.1
        p[20:41, 1, :, 2] = 0.15
        p[:, 0, :, 1] = np.arange(61)[:, None] * 0.0001
        s = support(p, 30)
        np.testing.assert_allclose(s.load[30], [1, 0])
        self.assertGreater(s.center[30, 0], s.center[0, 0])
        self.assertLess(s.center[30, 0], 0.1)
        self.assertAlmostEqual(s.shift[-1, 0, 1], -0.006)
        p[:, 0, :, 1] = -0.4
        transfer, lead = s.drive(p[:, :, 0], [0, -1])
        np.testing.assert_allclose(lead, 0.4)
        self.assertAlmostEqual(transfer[30], 1)
        p[30, :, :, 2] = 1
        with self.assertRaisesRegex(ValueError, "No support"):
            support(p, 30)

    @unittest.skipUnless(find_spec("osqp") and find_spec("scipy"), "optional OSQP")
    def test_articulated_balance_re_evaluates(self):
        patch = np.array([[-0.03, -0.03], [0.03, -0.03], [0.03, 0.03], [-0.03, 0.03]])

        def fk(xy):
            p = np.tile([0.08, 0, 0.85], (20, 1, 1))
            p[:, 0, :2] += xy * 0.8
            return p, [1.0], 1.0

        delta, stats = balance_fk(fk, [patch] * 20, 30)
        self.assertGreater(len(stats), 2)
        self.assertGreaterEqual(stats[-1][0].min(), 0)
        self.assertLess(delta[:, 0].max(), -0.05)
