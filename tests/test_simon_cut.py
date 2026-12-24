import shutil
from pathlib import Path
import unittest
import numpy as np
from operators import simon_cut as simon, sewn_project, tailoring

bridge = Path(simon.__file__).with_name("freesewing")


class FitTests(unittest.TestCase):
    def test_leash_after_static_fit(self):
        y, x = np.mgrid[:7, :9] * 0.015
        rest = np.stack([x, y], -1)
        skin = np.stack([x, y, x * 0], -1).reshape(-1, 3)
        p = tailoring.Pattern()
        ids = p.panel("sheet", rest, np.stack([x * 1.6, y, x * 0 + 0.012], -1))
        tri = p.parts["sheet"][3][:, [0, 1, 2]]

        def strain(fit):
            cache, _, idx = sewn_project.solve(
                p, skin, [skin], tri, {"left": ids[:, 0]}, fit_rest=fit
            )
            return abs(
                np.linalg.norm(np.diff(cache[0][idx[ids]], axis=1), axis=-1) / 0.015 - 1
            ).mean()

        self.assertLess(strain(True), strain(False) * 0.5)


@unittest.skipUnless(
    shutil.which("node") and (bridge / "node_modules/@freesewing/simon").exists(),
    "optional Simon install",
)
class SimonTests(unittest.TestCase):
    def test_simon(self):
        m = dict(
            biceps=350,
            chest=1000,
            hpsToBust=280,
            hpsToWaistBack=470,
            neck=380,
            shoulderToShoulder=450,
            shoulderSlope=13,
            waistToArmpit=210,
            waistToHips=130,
            waist=810,
            hips=840,
            shoulderToWrist=630,
            wrist=175,
        )
        d = simon.draft(m, svg=True)
        self.assertIn("<svg", d["svg"])
        p = simon.panels(d)
        self.assertEqual(p["sleeve"].shape, (29, 25, 2))
        rim = sum(simon.length(p[k][:13, -1]) for k in ("front", "back"))
        self.assertAlmostEqual(rim, simon.length(p["sleeve"][0]), delta=0.01)
        shorter = simon.panels(simon.draft(m, {"lengthBonus": 0.08}))
        self.assertAlmostEqual(
            p["front"][-1, 0, 1] - shorter["front"][-1, 0, 1], 0.102, places=4
        )
        with self.assertRaises(RuntimeError):
            simon.draft(m, {"hemStyle": "baseball"})
        with self.assertRaises(RuntimeError):
            simon.draft(dict(m, wrist=-1))
