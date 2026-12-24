from unittest import TestCase
from unittest.mock import patch
import numpy as np
from operators.native_drape import resettle
from operators.tailoring import Pattern


class RefineTest(TestCase):
    def test_budget_and_uv(self):
        p = Pattern()
        u, v = np.mgrid[0:4, 0:4] * 0.02
        chart = np.stack([u, v], -1)
        p.panel("sheet", chart, np.stack([u, v, u * 0], -1))
        x, _, i = p.join(p.arrays()[1])
        masks = np.zeros((13, 13))
        masks[0] = 1
        with patch(
            "operators.native_drape.simulate", side_effect=lambda g, *args, **kw: g
        ) as run:
            y, f, uv, grids = resettle(
                p,
                x,
                i,
                {"sheet": masks},
                None,
                frames=4,
                subdivision=4,
                coarse_mass=0.11,
                self_gap=0.012,
            )
        self.assertAlmostEqual(len(y) * run.call_args.kwargs["mass"], len(x) * 0.11)
        self.assertLess(run.call_args.kwargs["self_gap"], 0.005)
        np.testing.assert_array_equal(run.call_args.args[2][grids["sheet"]], masks)
        np.testing.assert_allclose(x, y[grids["sheet"][::4, ::4].ravel()], atol=1e-7)
        self.assertEqual(uv.shape, (len(f), 4, 2))
