import unittest
import numpy as np

from operators.portrait_run.strand_sheet import ribbon
from operators.portrait_run.portrait_readout import paired_probe, ratios


class TestPortraitReadout(unittest.TestCase):
    def test_guides(self):
        guides = [[[x, y, 0] for y in range(3)] for x in range(2)]
        paths, radii = ribbon(guides, 10, 12, np.random.default_rng(34))
        self.assertEqual(paths.shape, (10, 12, 3))
        self.assertTrue((radii[:, -1] < radii[:, 0]).all())
        np.testing.assert_array_equal(
            paths, ribbon(guides, 10, 12, np.random.default_rng(34))[0]
        )
        with self.assertRaises(ValueError):
            ribbon(guides[:1], 10, 12, np.random.default_rng(34))

    def test_ambiguous_markers(self):
        cams = np.array(
            [[[1, 0, 0, 12], [0, 1, 0, 35]], [[0.8, 0, 0.6, 25], [0, 1, 0, 17]]]
        )
        result = paired_probe(
            np.array([[32.0, 0, 0], [-32.0, 0, 0]]),
            np.array([[0.07, 0, 1], [-0.07, 0, 1]]),
            np.array([12.0, 12.0]),
            cams,
        )
        np.testing.assert_allclose(
            result["translated_centers_marker_change_px"], 0, atol=1e-12
        )
        self.assertGreater(np.min(result["fixed_centers_marker_change_px"]), 0.5)

    def test_in_plane_similarity(self):
        xy = np.random.default_rng(2).normal(size=(478, 2)) * 100
        other = xy @ np.array([[0.0, -2.0], [2.0, 0.0]]) + [25, 82]
        for key, value in ratios(xy).items():
            self.assertAlmostEqual(value, ratios(other)[key])
        with self.assertRaises(ValueError):
            ratios(np.zeros_like(xy))
