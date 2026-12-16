import unittest
from operators.portrait_run.detail_readout import align
import numpy as np
from types import SimpleNamespace
from operators.portrait_run.groom_field import interpolate, comb_short, comb
from operators.portrait_run.precision_look import iris
from operators.portrait_run.volume_fit import volume
from operators.portrait_run.render_constraints import partition
from operators.portrait_run.relief_pass import integrate


class TestPrecision(unittest.TestCase):
    def test_eye_alignment_preserves_aspect(self):
        p = np.zeros((478, 2))
        p[33] = [1.0, 2.0]
        p[263] = [25.0, 34.0]
        m = align(p, 160)
        np.testing.assert_allclose(
            p[[33, 263]] @ m[:, :2].T + m[:, 2], [[72.0, 86.4], [232.0, 86.4]]
        )
        np.testing.assert_allclose(m[:, :2] @ m[:, :2].T, 16 * np.eye(2), atol=1.0e-9)

    def test_signed_attribution(self):
        common, trust, skin, hair = partition(
            np.array([2.0, -1.0, -3.0]),
            np.array([2.0, -0.5, -3.0]),
            np.array([2.0, 4.0, -3.0]),
        )
        np.testing.assert_allclose(common, [2.0, 0.0, -3.0])
        self.assertLess(trust[1], 0.1)
        self.assertEqual(trust[0], 1.0)
        np.testing.assert_allclose(skin + hair, [0.0, 5.0, 0.0])
        with self.assertRaises(ValueError):
            partition(np.nan, 1.0, 1.0)

    def test_volume_sign_and_crop(self):
        c = np.array([[1.0, 0, 0, 6], [0, 1.0, 0, 6]])
        a = np.zeros((12, 12, 8))
        a[..., :7] = [-2, 1, 0, 1, 0, 0.95, 1]
        b = a.copy()
        b[..., 3] = -1
        points = np.array([[0.0, 0, 0], [22.0, 0, 0]])
        displacement, penalty, valid = volume([a, b], [c, c], points)
        self.assertEqual(valid.tolist(), [True, False])
        np.testing.assert_allclose(penalty[0], np.diag([0, 1, 0]))
        np.testing.assert_allclose(displacement, [[3.8, 0, 0], [0, 0, 0]])
        self.assertFalse(volume([a], [c], points)[2].any())

    def test_comb_space(self):
        field = np.zeros((5, 5, 5, 12), "f")
        field[..., 1] = np.arange(5)[:, None, None]
        v = interpolate(field, np.array([[1.25, 2.0, 0], [-1.0, 0, 0]]))
        np.testing.assert_allclose(v[:, 1], [1.25, 0])
        x = np.zeros((3, 7, 3), "f")
        x[:, :, 0] = np.linspace(0.01, 0.029, 7)
        out = comb(x, field, np.zeros(3), 1.0)
        np.testing.assert_array_equal(x[:, 0], out[:, 0])
        self.assertGreater(out[0, -1, 1], 0)
        front = np.ones((12, 12, 3))
        cam = np.array([[1.0, 0, 0, 4], [0, 1.0, 0, 6]])
        changed = comb_short(x, front, cam)
        np.testing.assert_array_equal(x[:, 0], changed[:, 0])
        np.testing.assert_allclose(
            np.linalg.norm(np.diff(x, axis=1), axis=-1),
            np.linalg.norm(np.diff(changed, axis=1), axis=-1),
            atol=1.0e-7,
        )
        self.assertGreater(changed[0, -1, 1], 0)

    def test_normal_solve(self):
        r = 12
        p = np.c_[np.indices((r, r)).reshape(2, -1).T, np.ones(r * r) * 38.0]
        ids = np.arange(r * r).reshape(r, r)[:-1, :-1].ravel()[:, None]
        faces = np.vstack([ids + [0, r, 1], ids + [r + 1, 1, r]])
        measure = SimpleNamespace(
            weight=np.ones(len(p)),
            offset=np.zeros(len(p)),
            normal=np.tile([0.0, 0, 1], (len(p), 1)),
        )
        np.testing.assert_allclose(integrate(p, faces, measure), 0.0, atol=1.0e-9)
        measure.offset[len(p) // 2] = 2.0
        v = integrate(p, faces, measure)
        self.assertGreater(v.max(), 0.001)
        self.assertLess(v.max(), 0.52)
        measure.weight[:] = 0
        with self.assertRaises(ValueError):
            integrate(p, faces, measure)

    def test_iris(self):
        x, y = np.mgrid[-10:11, -10:11]
        a = iris(np.ones((21, 21, 3)) * 0.36, np.array([0.05, 0.03, 0.01]), x, y)
        self.assertTrue(np.isfinite(a).all())
        self.assertLess(a[10, 10, 0], a[14, 10, 0])
        self.assertLess(a[14, 10, 0], a[18, 10, 0])
