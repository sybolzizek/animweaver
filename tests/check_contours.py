import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators"))
from surface_edit.contours import trace_edge, fit_curve, check_curve


class TestContours(unittest.TestCase):
    def setUp(self):
        self.m = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
        self.p = np.column_stack([np.arange(15, 55), np.full(40, 30.0), np.zeros(40)])
        a = np.zeros((64, 72))
        a[30:] = 180
        self.a = a
        self.b = np.roll(a, 3, 0)

    def test_known(self):
        t = trace_edge(self.a, self.b, self.p[:, :2])
        np.testing.assert_allclose(t["offset"], 3, atol=0.51)
        m = self.m.copy()
        m[0, :3] = [0.8, 0, 0.6]
        d, s = fit_curve(self.p, [(self.m, t), (m, t)])
        self.assertLess(abs(d[:, 1] - 3).mean(), 0.55)
        other = self.m.copy()
        other[0, :3] = [0.6, 0, 0.8]
        self.assertEqual(check_curve(self.p, d, s, (other, t))["status"], "improved")
        self.assertEqual(check_curve(self.p, -d, s, (other, t))["status"], "no_gain")

    def test_mask(self):
        t = trace_edge(self.a, self.b, self.p[:, :2], visible=np.zeros(40, bool))
        d, s = fit_curve(self.p, [(self.m, t)])
        self.assertFalse(d.any())
        self.assertEqual(
            check_curve(self.p, d, s, (self.m, t))["status"], "insufficient"
        )
        self.assertFalse(
            trace_edge(self.a, 180 - self.b, self.p[:, :2])["weight"].any()
        )

    def test_radial(self):
        from surface_edit.contours import radial_profile

        a = np.linspace(0, 1.8, 91)
        p = np.c_[np.sin(a), -np.cos(a)]
        b = radial_profile(10 * p, 8 * p[::10], center=[0, 0], bins=31)
        np.testing.assert_allclose(b[:, 3], -2, atol=1e-8)
        with self.assertRaises(ValueError):
            radial_profile(p[:1], p, center=[0, 0])
