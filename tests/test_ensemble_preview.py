import unittest
import numpy as np
from operators.ensemble_preview import clock, step_track, balance


class Preview(unittest.TestCase):
    def test_transfer(self):
        times, t = clock(dict(lead=0.25, shift=0.5, settle=0.25))
        p, w = step_track(
            t, [0, 0, 0], [(times["lead"], times["shift"], [0.4, 0, 0], 0.07)]
        )
        np.testing.assert_allclose(p[:7], 0)
        np.testing.assert_allclose(p[18:], np.tile([0.4, 0, 0], (7, 1)))
        self.assertAlmostEqual(max(w), 1)

    def test_reach(self):
        n = 25
        feet = np.tile([[0, 0.1, 0], [0, -0.1, 0]], (n, 1, 1))
        ref = np.tile([0, 0, 1, 0, 0], (n, 1))
        q = balance(ref, feet, np.zeros((n, 2)), feet, [0.8, 0.8], np.zeros_like(feet))
        self.assertTrue(np.all(np.isfinite(q)))
        self.assertLessEqual(q[:, 2].max(), 0.8)

    def test_redirect_plant(self):
        from operators.ensemble_preview import redirect

        t = np.arange(25)
        d = {"Ahands": np.zeros((25, 2, 3))}
        redirect(
            t,
            d,
            "A",
            [
                ((0.1, 0, 0), 0, [(4, 16, (0.18, 0.2, 0), 0.07, 45)]),
                ((-0.1, 0, 0), -10, []),
            ],
            [(0, 0, 0, 0, 0, 0), (24, 25, 30, 45, 0, 0)],
            [(0, 0, 0, 0.72, 0, 0), (24, 0.04, 0.1, 0.75, 0, 0)],
            {},
            hip_width=0.2,
            leg_length=0.83,
        )
        np.testing.assert_allclose(d["Aheading"][16:, 0], 45)
        np.testing.assert_allclose(d["Aheading"][:, 1], -10)
        np.testing.assert_allclose(np.diff(d["Afeet"][16:], axis=0), 0, atol=1e-8)
        self.assertTrue(np.isfinite(d["Aroot"]).all())
