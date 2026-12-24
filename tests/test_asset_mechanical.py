import unittest
import numpy as np
from operators.asset_parts import fit, assemble
from operators.asset_mechanical import solve
from operators.reference_volume import View


class Mechanical(unittest.TestCase):
    def test_two_view_stack(self):
        y, x = np.indices((96, 96))
        r = np.hypot(x - 48, y - 48)
        views = [
            View(r < 42, [[48 * np.cos(a), 0, -48 * np.sin(a), 48], [0, -48, 0, 48]])
            for a in (0, 0.16)
        ]
        plane = fit(views[0], np.zeros_like(x), r < 42, thickness=0.04)[:2]
        masks = {"plate": r < 31, "cap": r < 15}
        specs = [
            dict(
                name=k,
                on=parent,
                view=0,
                fit=dict(thickness=0.08, embed=0.01),
                profile=profile,
            )
            for k, parent, profile in [
                ("plate", "root", "lip"),
                ("cap", "plate", "ring"),
            ]
        ]
        parts = list(assemble(*plane, views, specs, masks))
        for *_, info in parts:
            info["surface"] = "plane"
        im = np.repeat(
            (
                (np.hypot(x - 50, y - 48) < 31) * 120
                + (np.hypot(x - 50, y - 48) < 15) * 120
            ).astype("uint8")[:, :, None],
            3,
            2,
        )
        result = solve(plane, views, [im, im], specs, parts)
        for p, f, uv, info in result:
            self.assertEqual(len(info["rim_views"]), 2)
            self.assertGreater(info["rim_motion"], 0.001)
            n = len(p) // 2
            self.assertTrue(np.all(p[:n, 2] > p[n:, 2]))
            self.assertGreater(np.ptp(p[:n, 2]), 0.01)
        self.assertGreater(result[0][0][:, 0].mean() - parts[0][0][:, 0].mean(), 0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            solve(None, [], [], [{}], [])
