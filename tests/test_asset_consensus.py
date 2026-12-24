import unittest
import numpy as np
from operators.asset_consensus import surface
from operators.asset_parts import fit
from operators.reference_volume import View, normals


class Consensus(unittest.TestCase):
    def test_selection(self):
        x, y = np.mgrid[-1:1:13j, -1:1:13j].reshape(2, -1)
        xy = np.c_[x, y]
        for tag, z in [
            ("plane", x + y),
            ("barrel", (x + y) ** 2),
            ("quadratic", x * x + y * y),
        ]:
            result, name = surface(xy, z, np.ones_like(x), noise=0.01)
            self.assertEqual(name, tag)
            np.testing.assert_allclose(result, z, atol=1e-8)
        z = x + y
        z[0] += 9
        pred, _ = surface(xy, z, np.ones_like(x), kind="plane", noise=0.01)
        self.assertLess(abs(pred[0] + 2), 0.01)

    def test_winding(self):
        yy, xx = np.indices((64, 64))
        mask = (xx - 32) ** 2 + (yy - 32) ** 2 < 21**2
        v = View(mask, [[0, 40, 0, 32], [0, 0, -40, 32]])
        p, f, _ = fit(v, np.zeros_like(xx), mask, thickness=0.03)
        n = len(p) // 2
        face = f[(f < n).all(1)]
        self.assertTrue((normals(p[:n], face) @ v.axis > 0.99).all())
        a, b, c = p[f].transpose(1, 0, 2)
        self.assertGreater((np.cross(a, b) * c).sum(), 0)
