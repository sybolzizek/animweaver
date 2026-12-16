import unittest
import numpy as np
from operators.tailoring import Pattern


class TailoringTest(unittest.TestCase):
    def setUp(self):
        self.p = Pattern()
        u, v = np.mgrid[0:1:4j, 0:1:6j]
        self.xy = np.stack([u, v], 2)
        self.xyz = np.stack([u, v, u * 0], 2)
        self.a = self.p.panel("A", self.xy, self.xyz)
        self.b = self.p.panel("B", self.xy, self.xyz + [1.2, 0, 0], True)

    def test_seam(self):
        self.p.sew(self.a[-1], self.b[0, ::-1], True)
        _, x, f, e, _ = self.p.arrays()
        self.assertEqual(len(e), 6)
        v, q, ids = self.p.join(x)
        self.assertEqual(len(v), 42)
        np.testing.assert_array_equal(ids[self.a[-1]], ids[self.b[0]])
        np.testing.assert_allclose(v[ids[self.a[-1]], 0], 1.1)
        self.assertEqual(f.shape, q.shape)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self.p.sew(self.a[-1], self.b[0, 1:])
        with self.assertRaises(ValueError):
            self.p.panel("A", self.xy, self.xyz)
        self.p.sew(self.a[0], self.a[1])
        with self.assertRaises(ValueError):
            self.p.arrays()
