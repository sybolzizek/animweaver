from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators"))
from surface_edit.strands import transport_strands


class StrandTests(unittest.TestCase):
    def test_roots_and_tips(self):
        p = np.arange(18.0).reshape(2, 3, 3)
        q = transport_strands(p, lambda x: x, length=[1, 2], tip_offset=[1, 0, 0])
        np.testing.assert_allclose(q[:, 0], 2 * p[:, 0])
        np.testing.assert_allclose(q[:, -1] - q[:, 0], [[13, 12, 12], [25, 24, 24]])
        with self.assertRaises(ValueError):
            transport_strands(p, lambda x: x, length=-1)

    def test_guide_bundle(self):
        from surface_edit.strands import guide_bundle

        p = np.column_stack([np.zeros((20, 2)), np.arange(20)])
        w = np.linspace(0, 1, len(p))
        q = guide_bundle(p, w, 32, seed=2)
        np.testing.assert_array_equal(q, guide_bundle(p, w, 32, seed=2))
        np.testing.assert_allclose(q[:, 0], 0)
        np.testing.assert_allclose(q[:, :, 2], np.tile(p[:, 2], (32, 1)))
        self.assertGreater(q[:, -1, 0].std(), 0.01)
        with self.assertRaises(ValueError):
            guide_bundle(p * 0, w, 32)
        varied = guide_bundle(p, w, 32, seed=2, tip_spread=0.18)
        np.testing.assert_array_equal(varied[:, 0], q[:, 0])
        self.assertGreater(varied[:, -1, 2].std(), 0.1)
