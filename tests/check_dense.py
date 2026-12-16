import numpy as np
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators"))
from surface_edit.dense import fuse_vertices, track_vertices, patch_vertices


class DenseTests(unittest.TestCase):
    def setUp(self):
        self.p = np.array(
            [(x, y, x) for x in range(24, 104) for y in range(24, 104)], float
        )
        self.m = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
        self.side = self.m[:, [2, 1, 0, 3]]

    def test_motion(self):
        a = np.random.default_rng(3).integers(0, 256, (128, 128), dtype=np.uint8)
        b = np.roll(a, (1, 2), (0, 1))
        vis = np.arange(len(self.p)) > 49
        for tracker in [track_vertices, patch_vertices]:
            obs = [tracker(self.p, m, a, b, vis) for m in (self.m, self.side)]
            r = fuse_vertices(self.p, obs, damping=0, tolerance=0.1)
            n = r["accepted"].sum()
            print(tracker.__name__, n)
            self.assertGreater(n, len(self.p) * 0.8)
            self.assertFalse(r["accepted"][:50].any())
            self.assertLess(
                np.median(
                    np.linalg.norm(r["offset"][r["accepted"]] - [2, 1, 2], axis=1)
                ),
                0.1,
            )

    def test_ambiguity(self):
        v = np.ones((len(self.p), 2))
        for m, w in [(self.m, 1), (self.side, 0)]:
            self.assertFalse(
                fuse_vertices(self.p, [(self.m, v, 1), (m, v, w)])["accepted"].any()
            )
        self.assertFalse(
            fuse_vertices(self.p, [(self.m, v, 1), (self.side, -v, 1)], tolerance=0.5)[
                "accepted"
            ].any()
        )

    def test_flat(self):
        a = np.full((128, 128), 128, np.uint8)
        for tracker in [track_vertices, patch_vertices]:
            self.assertFalse(
                tracker(self.p, self.m, a, a, np.ones(len(self.p)))[2].any()
            )
