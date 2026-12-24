import unittest
import numpy as np
from operators.impulse import transfer


class TestImpulse(unittest.TestCase):
    def test_contact(self):
        hit = transfer(60, 0.45, energy=50)
        miss = transfer(60, 0.45, energy=50, withdraw=True)
        first = np.flatnonzero(hit["impulse"])[0]
        np.testing.assert_allclose(hit["distance"][:first], miss["distance"][:first])
        self.assertEqual(miss["impulse"].sum(), 0)
        self.assertGreater(hit["pad"].max(), 0)
        self.assertGreater(miss["distance"][:, 3].max(), hit["distance"][:, 3].max())
        self.assertLessEqual(np.max(hit["distance"][:, 3] - hit["pad"]), 0.450001)
        # Internal forces must cancel when summed over the chain.
        dp = np.diff(hit["momentum"].sum(axis=1))
        np.testing.assert_allclose(
            dp, hit["base_impulse"][1:] - hit["impulse"][1:], atol=1e-8
        )

    def test_timing(self):
        a = transfer(50, 0.45, energy=1)
        b = transfer(50, 0.45, energy=13, count=2, tempo=1.14)
        self.assertEqual(len(b["events"]), 2)
        self.assertGreater(a["attack"], b["attack"])
        self.assertLess(a["impulse"].sum(), b["impulse"].sum())
        for time in b["events"]:
            self.assertGreater(b["impulse"][int(time) - 3 : int(time) + 2].sum(), 0)

    def test_invalid(self):
        for bad in [
            dict(energy=-1),
            dict(energy=1, frames=4),
            dict(energy=1, pad_mass=0),
        ]:
            with self.assertRaises(ValueError):
                transfer(60, 0.45, **bad)
