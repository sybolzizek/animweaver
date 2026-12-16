import unittest
import numpy as np
from operators.surface_edit.material_gain import surface_gain
from operators.surface_edit.sculpt_transport import sculpt_flow


class TestRegisteredSculpt(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                           [10., 0., 0.], [11., 0., 0.], [10., 1., 0.]])
        self.f = np.array([[0, 1, 2], [3, 4, 5]])

    def test_local_repair_preserves_other_region(self):
        def field(x):
            v = np.zeros_like(x)
            v[1, 0] = -2.
            v[3:, 2] = .3
            return v

        q, retention, report = sculpt_flow(self.p, self.f, field, radius=1.5)
        self.assertTrue(report["within_bounds"])
        self.assertLess(retention[1], 1.)
        np.testing.assert_allclose(q[3:, 2], .3)
        np.testing.assert_array_equal(retention[3:], 1.)
        with self.assertRaises(ValueError):
            sculpt_flow(self.p, self.f, field, radius=1.5, retries=0)

    def test_invalid_velocity(self):
        with self.assertRaises(ValueError):
            sculpt_flow(self.p, self.f, lambda x: x[:, :2], radius=.1)

    def test_identity_and_mask(self):
        a = np.full((8, 8, 3), .3)
        w = np.ones((8, 8))
        w[:3] = 0.
        b = a.copy()
        b[:3] = .9
        gain, detail = surface_gain(a, b, w)
        np.testing.assert_allclose(gain, 1.)
        np.testing.assert_allclose(detail, 0.)

    def test_gain_is_bounded(self):
        a = np.ones((8, 8, 3))
        w = np.ones((8, 8))
        gain, _ = surface_gain(a, a*0, w, limit=.75)
        np.testing.assert_allclose(gain, np.exp(.75))
        with self.assertRaises(ValueError):
            surface_gain(a, a, w*2)

