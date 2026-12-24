import unittest
from importlib.util import find_spec

import numpy as np

from operators.muscle_volume import muscle_envelope
from operators.soft_motion import fit_depth


@unittest.skipUnless(find_spec("scipy"), "optional scipy")
class TestMuscleEnvelope(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[0.0, 0, 0], [0.005, 0, 0], [0.01, 0, 0]])
        self.n = np.tile([0.0, 0, 1], (3, 1))
        self.edges = np.array([[0, 1], [1, 2]])
        self.source = (self.p[:1], [[0, 0, 0.02]], [0, 1], 0.01, [1, 1, 0])

    def solve(self, sources, **kwargs):
        return muscle_envelope(self.p, self.n, self.edges, sources, **kwargs)

    def test_shared_budget(self):
        rest, modes = self.solve(dict(a=self.source, b=self.source), smoothing=0)
        np.testing.assert_allclose(rest[:, 2], [0.01, 0.01, 0])
        np.testing.assert_allclose(modes["a"][0] + modes["b"][0], 2 * rest)
        np.testing.assert_array_equal(modes["a"][1], [0, 1])
        clipped, _ = self.solve(dict(a=self.source), limit=0.003)
        self.assertAlmostEqual(clipped.max(), 0.003)

    def test_no_diffusion_through_mask(self):
        source = (*self.source[:4], [1, 0, 1])
        rest, modes = self.solve(dict(a=source), radius=0.002, smoothing=5)
        self.assertGreater(rest[0, 2], 0)
        np.testing.assert_array_equal(rest[1:], 0)
        np.testing.assert_array_equal(modes["a"][0][1:], 0)

    def test_ignore_inward_source(self):
        self.n *= -1
        rest, modes = self.solve(dict(a=self.source))
        np.testing.assert_array_equal(rest, 0)
        self.assertFalse(modes)

    def test_invalid_sources(self):
        for field, value in [(2, [0]), (3, np.nan), (4, -1)]:
            source = list(self.source)
            source[field] = value
            with self.assertRaises(ValueError):
                self.solve(dict(a=self.source, b=source))

    def test_depth_chart(self):
        p = np.array([[-1, 3, 1], [1, 3, 1], [5, 4, 2], [1, 5, 1], [1, 3, 1]])
        u = np.arange(4.0)
        z = u[None, :] + 2 * u[:, None]
        result = fit_depth(p, u, u, z + 1, [1, 1, 1, 0, 0.5], mirror=True)
        np.testing.assert_allclose(result[:, 1], [4, 4, 4, 5, 3.5])
        np.testing.assert_array_equal(result[:, [0, 2]], p[:, [0, 2]])
        with self.assertRaises(ValueError):
            fit_depth(p, u, u, z[:-1], 1)
        with self.assertRaises(ValueError):
            fit_depth(p, u, u, z, 2)
