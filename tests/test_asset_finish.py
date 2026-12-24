import unittest
from importlib.util import find_spec
import numpy as np
from operators.asset_surface import select_finish, finish, observe_depth, carrier


class Finish(unittest.TestCase):
    def test_gate(self):
        a = np.full((48, 48, 3), 110, np.uint8)
        b = a.copy()
        b[15:26] = 220
        refs = dict(first=b, second=a)
        base = dict(first=a, second=a)
        masks = {k: dict(frame=np.ones(a.shape[:2])) for k in refs}
        result = select_finish(
            refs, dict(base=base, bad=dict(first=b, second=b), good=refs), masks
        )
        self.assertEqual(result["winner"], "good")
        self.assertTrue(result["report"]["bad"]["regressions"])
        with self.assertRaises(ValueError):
            select_finish(refs, dict(base=dict(first=a)), masks)

    @unittest.skipUnless(find_spec("pymeshlab"), "optional remesher")
    def test_plane(self):
        v = observe_depth(
            [[100, 0, 32], [0, 100, 32], [0, 0, 1]], np.eye(4), np.ones((65, 65))
        )
        p, f = carrier(v, stride=5)
        result = finish(p + [0, 0, 0.01], f, {0: v}, edge=0.03, limit=0.04, steps=3)
        q, t = result["positions"], result["faces"]
        self.assertTrue(np.isfinite(q).all())
        self.assertLess(t.max(), len(q))
        self.assertLess(np.median(abs(q[:, 2] - 1)), 0.005)
        self.assertNotEqual(len(f), len(t))

    @unittest.skipUnless(find_spec("pymeshlab"), "optional remesher")
    def test_component_masks(self):
        from operators.asset_surface import finish_parts

        v = observe_depth(
            [[100, 0, 32], [0, 100, 32], [0, 0, 1]], np.eye(4), np.ones((65, 65))
        )
        p, f = carrier(v, stride=5)
        result = finish_parts(
            {1: (p, f), 2: (p + 0.01, f)},
            {0: v},
            {0: np.ones((65, 65))},
            edge=0.03,
            limit=0.04,
            steps=2,
        )
        self.assertEqual(result[1]["observed"], [0])
        self.assertFalse(result[2]["observed"])
        np.testing.assert_array_equal(result[2]["positions"], p + 0.01)
