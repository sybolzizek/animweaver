"""Optional backend integration tests, run where MuJoCo is installed."""

import unittest
from importlib.util import find_spec
import numpy as np
from operators.impact import rigid_contacts


@unittest.skipUnless(
    find_spec("mujoco") and find_spec("scipy"), "optional rigid-body backend"
)
class RigidTests(unittest.TestCase):
    def test_drop_then_roll(self):
        cloud = np.array(
            [
                [a, b, c]
                for a in (-0.02, 0.02)
                for b in (-0.012, 0.012)
                for c in (-0.005, 0.005)
            ]
        )
        result = rigid_contacts(
            [cloud],
            [0.022],
            [[0, 0, 0.2]],
            [[1, 0, 0, 0]],
            [[0, 0, 0]],
            [[0, 0, 0]],
            [0, 0.05, 0.14, 0.31, 0.84],
        )
        self.assertAlmostEqual(
            result.positions[1, 0, 2], 0.2 - 0.5 * 9.81 * 0.05**2, delta=0.0001
        )
        self.assertAlmostEqual(result.positions[-1, 0, 2], 0.005, delta=0.0001)
        self.assertAlmostEqual(result.contacts[0][0], np.sqrt(0.39 / 9.81), delta=0.001)
        self.assertTrue(all((i, j) == (-1, 0) for _, i, j, _, _ in result.contacts))
        np.testing.assert_allclose(
            np.linalg.norm(result.rotations, axis=2), 1, atol=1.0e-7
        )

    def test_pair_transmits_momentum(self):
        cloud = np.array(
            [
                [a, b, c]
                for a in (-0.01, 0.01)
                for b in (-0.01, 0.01)
                for c in (-0.01, 0.01)
            ]
        )
        result = rigid_contacts(
            [cloud] * 2,
            [0.01] * 2,
            [[0, 0, 1], [0.05, 0, 1]],
            [[1, 0, 0, 0]] * 2,
            [[1, 0, 0], [0, 0, 0]],
            [[0, 0, 0]] * 2,
            [0, 0.02, 0.08],
        )
        self.assertTrue(any({i, j} == {0, 1} for _, i, j, _, _ in result.contacts))
        self.assertGreater(result.positions[-1, 1, 0], 0.07)
        self.assertAlmostEqual(sum(result.positions[-1, :, 0]), 0.13, delta=1.0e-5)

    def test_invalid_clock(self):
        with self.assertRaises(ValueError):
            rigid_contacts(
                [[]], [1], [[0] * 3], [[1, 0, 0, 0]], [[0] * 3], [[0] * 3], [0.2, 0.1]
            )


if __name__ == "__main__":
    unittest.main()
