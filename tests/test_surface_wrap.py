import unittest
from importlib.util import find_spec
import numpy as np
from operators.surface_wrap import wrap_patch, transport_weights


@unittest.skipUnless(find_spec("scipy"), "optional scipy")
class WrapTest(unittest.TestCase):
    def setUp(self):
        x, y = np.mgrid[-0.08:0.081:0.0025, -0.08:0.081:0.0025].reshape(2, -1)
        self.v = np.stack([x, y, 0 * x], axis=1)
        self.p = np.array(
            [[0.0, 0.0, 0.01], [0.01, 0, 0.01], [0.0, 0.01, 0.01], [0.2, 0, 0.02]]
        )
        self.opts = dict(direction=(0, 0, 1), radius=0.005, blur=0.01, padding=0.003)

    def test_visible_layer_and_transfer(self):
        v = np.vstack([self.v, self.v + [0, 0, 0.025]])
        d, A = wrap_patch(self.p, v, [1, 0.5, 0, 1], **self.opts)
        np.testing.assert_allclose(d[:, 2], [0.018, 0.009, 0, 0], atol=0.0004)
        np.testing.assert_allclose(d[:, :2], 0)
        b = np.repeat(np.eye(2), len(self.v), axis=0)
        a = np.tile([1, 0], (4, 1))
        w = transport_weights(a, b, A)
        from scipy.sparse import csr_matrix

        np.testing.assert_allclose(transport_weights(a, csr_matrix(b), A), w)
        np.testing.assert_allclose(w[:, 1], [1, 0.5, 0, 0], atol=1e-8)
        np.testing.assert_allclose(w.sum(1), 1)

    def test_translation_and_ablation(self):
        cap = self.v[np.linalg.norm(self.v, axis=1) < 0.023] + [0, 0, 0.01]
        inner = np.vstack([self.v, cap])
        d, _ = wrap_patch(self.p, inner, 1, **self.opts)
        bare, _ = wrap_patch(self.p, self.v, 1, **self.opts)
        self.assertGreater(d[0, 2] - bare[0, 2], 0.008)
        shift = np.array([3.0, -2.0, 10.0])
        other, _ = wrap_patch(self.p + shift, inner + shift, 1, **self.opts)
        np.testing.assert_allclose(d, other, atol=1e-7)

    def test_invalid_mask_and_no_support(self):
        with self.assertRaises(ValueError):
            wrap_patch(self.p, self.v, -1, **self.opts)
        for mask in [0, 1]:
            d, A = wrap_patch(self.p, self.v + [1, 0, 0], mask, **self.opts)
            np.testing.assert_array_equal(d, 0)
            self.assertEqual(A.nnz, 0)
