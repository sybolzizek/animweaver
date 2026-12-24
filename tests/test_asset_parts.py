import unittest
import numpy as np
from operators.asset_parts import fit, assemble
from operators.reference_volume import View


class Parts(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((72, 72))
        self.mask = (x - 36) ** 2 + (y - 36) ** 2 < 26**2
        self.view = View(self.mask, [[32, 0, 0, 36], [0, -32, 0, 36]])
        self.flat = np.zeros((72, 72))

    def test_contact(self):
        for kw, expected in [
            (dict(embed=0.03), -0.03),
            (dict(gap=0.02), 0.02),
            ({}, 0),
        ]:
            p, f, r = fit(self.view, self.flat, self.mask, thickness=0.08, **kw)
            np.testing.assert_allclose(r["back_gap"], expected, atol=1e-6)
            edges = np.sort(np.c_[f.ravel(), np.roll(f, 1, axis=1).ravel()], axis=1)
            self.assertTrue(
                np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2)
            )
            self.assertAlmostEqual(np.ptp(p[:, 2]), 0.08)

    def test_stack(self):
        p, f, _ = fit(self.view, self.flat, self.mask, thickness=0.1)
        specs = [
            dict(name=k, on=parent, view=0, fit=dict(thickness=0.1, embed=0.02))
            for k, parent in [("plate", "root"), ("cap", "plate")]
        ]
        y, x = np.indices(self.flat.shape)
        masks = dict(
            plate=(x - 36) ** 2 + (y - 36) ** 2 < 18**2,
            cap=(x - 36) ** 2 + (y - 36) ** 2 < 10**2,
        )
        first, last = assemble(p, f, [self.view], specs, masks)
        self.assertAlmostEqual(last[0][:, 2].max(), 0.26, places=5)
        with self.assertRaises(ValueError):
            list(assemble(p, f, [self.view], specs[::-1], masks))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            fit(self.view, self.flat, self.mask, thickness=0.1, gap=0.1, embed=0.02)
        with self.assertRaises(ValueError):
            fit(self.view, self.flat + np.nan, self.mask, thickness=0.1)
