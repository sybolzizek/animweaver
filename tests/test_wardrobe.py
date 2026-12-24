from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
import numpy as np
from operators.wardrobe import save_cut, load_cut, fasten, surface_socket
from operators.tailoring import Pattern


class WardrobeTest(unittest.TestCase):
    def setUp(self):
        self.p = Pattern()
        a, b = np.mgrid[0:3, 0:5]
        xy = np.stack([a, b], -1) * 0.03
        self.left = self.p.panel("left", xy, np.stack([a, b, a * 0], -1) * 0.03)
        self.right = self.p.panel(
            "right", xy, np.stack([4 - a, b, a * 0], -1) * 0.03, True
        )
        self.p.sew(self.left[-1], self.right[-1])
        self.m = np.repeat(np.eye(4)[None], 8, axis=0)
        self.m[:, 1, 3] = np.linspace(0, 0.45, 8)

    def test_roundtrip_and_free_vertices(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "asset.npz"
            save_cut(path, self.p, {"edge": self.left[-1]})
            p, bind = load_cut(path)
            for x, y in zip(self.p.arrays(), p.arrays()):
                np.testing.assert_array_equal(x, y)
            for shift in [0.3, -0.5]:
                m = self.m.copy()
                m[:, 1, 3] *= shift
                q, w, f, ind = fasten(p, bind, 8, {"edge": m})
                np.testing.assert_array_equal(ind[self.left[-1]], ind[self.right[-1]])
                self.assertEqual(w.sum(), 5)
                self.assertEqual(len(f), 16)
                self.assertEqual(np.ptp(q[:, w == 0], axis=0).max(), 0)
                np.testing.assert_allclose(
                    q[-1, w == 1, 1] - q[0, w == 1, 1], 0.45 * shift
                )

    def test_ambiguous_fastening(self):
        with self.assertRaisesRegex(ValueError, "Competing"):
            fasten(
                self.p,
                {"x": self.left[-1], "y": self.right[-1]},
                8,
                {"x": self.m, "y": self.m},
            )

    def test_ports(self):
        for tracks in [{}, {"x": self.m[1:]}, {"x": self.m[::-1]}]:
            with self.assertRaises(ValueError):
                fasten(self.p, {"x": self.left[0]}, 8, tracks)

    def test_moving_socket_with_flipped_chart(self):
        x, w, f, ind = fasten(self.p, {}, 2, {})
        x[1] += np.array([0.1, -0.3, 0.25])
        for side, ids in [("left", self.left), ("right", self.right)]:
            cache = {"xyz": x, "faces": f, "grid_" + side: ind[ids]}
            m = surface_socket(cache, side, 1, 0.25, offset=0.003)
            np.testing.assert_allclose(m[0, :3, 3], [0.06, 0.03, 0.003])
            np.testing.assert_allclose(m[1, :3, 3] - m[0, :3, 3], [0.1, -0.3, 0.25])
            np.testing.assert_allclose(np.linalg.det(m), 1)
            with self.assertRaises(ValueError):
                surface_socket(cache, side, -0.1, 0.25)

    def test_free(self):
        x, w, f, ind = fasten(self.p, {}, 2, {})
        self.assertFalse(w.any())
        np.testing.assert_array_equal(x[0], x[1])
