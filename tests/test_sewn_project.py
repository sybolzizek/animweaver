from unittest import TestCase
import numpy as np
from operators.tailoring import Pattern
from operators import sewn_project as sp, cloth_finish as cf, textile, sleeved_cut


class SewnTests(TestCase):
    def setUp(self):
        v, u = np.mgrid[0:7, 0:6] * 0.02
        self.p = Pattern()
        self.uv = np.stack([u, v], -1)
        self.x = np.stack([u, v, u * 0 + 0.02], -1)
        self.a = self.p.panel("a", self.uv, self.x)
        self.b = self.p.panel("b", self.uv, self.x + [0.1, 0, 0])
        self.p.sew(self.a[:, -1], self.b[:, 0])

    def test_edge_uv(self):
        pts, f, i = self.p.join(self.p.arrays()[1])
        y, faces, uv, g = cf.finish(self.p, np.array([pts]), i)
        np.testing.assert_array_equal(g["a"][:, -1], g["b"][:, 0])
        self.assertEqual(len(faces), len(f) * 9)
        self.assertEqual(uv.shape, (len(faces), 4, 2))
        np.testing.assert_allclose(y[0, g["a"][::3, ::3]], self.x, atol=1e-7)

    def test_compression(self):
        ref = self.x
        np.testing.assert_allclose(
            cf.chart_finish(ref, ref), cf.refine(ref, 3), atol=1e-9
        )
        squashed = ref * [0.8, 1, 1]
        self.assertGreater(np.ptp(cf.chart_finish(ref, squashed)[..., 2]), 0.001)
        self.assertLess(np.ptp(cf.chart_finish(ref, ref * [1.2, 1, 1])[..., 2]), 1e-9)

    def test_motion(self):
        skin = self.x.reshape(-1, 3) - [0, 0, 0.02]
        tri = self.p.parts["a"][3][:, [0, 2, 1]]
        out, f, i = sp.solve(
            self.p, skin, np.array([skin, skin + [0.03, 0, 0]]), tri, {"fix": self.a[0]}
        )
        np.testing.assert_array_equal(i[self.a[:, -1]], i[self.b[:, 0]])
        shift = (out[1] - out[0])[:, 0]
        # Sparse fastenings track the skin while free cloth lags the sudden start.
        np.testing.assert_allclose(shift[i[self.a[0]]], 0.03, atol=0.001)
        self.assertTrue(0 < shift.mean() < shift[i[self.a[0]]].min())
        with self.assertRaises(ValueError):
            sp.solve(self.p, skin, [skin], tri, {}, fps=0)

    def test_transport(self):
        p = self.x.reshape(-1, 3)
        R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        q = p + [0, 0, 0.05]
        np.testing.assert_allclose(sp.binding(q, p)(p @ R + 1), q @ R + 1, atol=1e-7)

    def test_trim(self):
        x = self.x[None, 0]
        pts, f, uv = textile.patch_mesh(
            textile.sweep(
                x, np.broadcast_to([0, 0, 1], x.shape), [(-0.01, 0), (0.01, 0)]
            )
        )
        self.assertEqual(len(f), 5)
        self.assertAlmostEqual(np.ptp(pts[:, :, 1]), 0.02)

    def test_sleeves(self):
        z, a = np.meshgrid(np.linspace(0.7, 1.5, 150), np.linspace(0, 2 * np.pi, 64))
        points = np.stack(
            [np.where(z > 1.37, 0.055, 0.15) * np.cos(a), 0.11 * np.sin(a), z], -1
        ).reshape(-1, 3)
        bones = {"neck": [0, 0, 1.38]}
        for k, s in [("L", 1), ("R", -1)]:
            bones[k] = [
                [s * 0.175, 0, 1.29],
                [s * 0.33, 0, 1.1],
                [s * 0.45, -0.18, 0.98],
            ]
        p, split = sleeved_cut.block(points, bones)
        _, f, i = p.join(p.arrays()[1])
        self.assertEqual(len(sleeved_cut.mounts(p, split)), 3)
        for face in f:
            self.assertEqual(len(set(face)), 4)
        a, b = p.arrays()[3].T
        np.testing.assert_array_equal(i[a], i[b])

    def test_stitches_follow(self):
        path = np.stack([self.x[0], self.x[0] + [0.02, 0.01, 0]])
        pts, faces = textile.topstitch(path, [0, 0, 1])
        np.testing.assert_allclose(pts[1], pts[0] + [0.02, 0.01, 0], atol=1e-8)
        self.assertLess(faces.max(), pts.shape[1])
        with self.assertRaises(ValueError):
            textile.topstitch(path, [0, 0, 1], pitch=0)

    def test_fair_cache(self):
        pts, f, i = self.p.join(self.p.arrays()[1])
        mid = i[self.a[3, 3]]
        pts[mid, 2] += 0.01
        frame = cf.fair_cache(pts[None], f)[0]
        np.testing.assert_allclose(frame[i[self.a[0]]], pts[i[self.a[0]]])
        self.assertLess(frame[mid, 2], pts[mid, 2])

    def test_attachments(self):
        from operators.wardrobe import sliding_anchors

        skin = self.x.reshape(-1, 3)
        guides = np.array([skin, skin]) + [0, 0, 0.01]
        weights = np.zeros(len(skin))
        weights[0] = 1
        tri = self.p.parts["a"][3][:, [0, 2, 1]]
        sliding_anchors(
            guides, weights, np.arange(12), [skin, skin + [0, 0, 0.05]], tri
        )
        np.testing.assert_allclose(
            guides[1, 1:12], guides[0, 1:12] + [0, 0, 0.05], atol=1e-10
        )
        np.testing.assert_array_equal(guides[1, 0], guides[0, 0])
        np.testing.assert_array_equal(weights[12:], 0)
