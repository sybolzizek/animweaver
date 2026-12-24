from unittest import TestCase
import numpy as np
from operators.asset_surface import observe_depth, carrier, fuse, fit
from operators.asset_feedback import _buffer, _edges, pixel_gate


class Feedback(TestCase):
    def test_joint(self):
        K = np.array([[100, 0, 48], [0, 100, 48], [0, 0, 1]])

        def view(x):
            T = np.eye(4)
            T[0, 3] = -x
            return observe_depth(K, T, np.ones((97, 97)))

        views = {0: view(0), 1: view(0.12)}
        p, f = carrier(views[0], stride=6)
        p *= 1.03
        y, x = np.indices((97, 97))
        a = 0.5 + 0.23 * np.sin(0.43 * x) + 0.2 * np.cos(0.37 * x + 0.3 * y)
        t = fuse(views, voxel=0.018, stride=2)
        r = fit(
            p,
            f,
            t,
            views=views,
            images={0: a, 1: np.roll(a, -12, 1)},
            pins=[90],
            radius=0.095,
            limit=0.06,
            validation={2: view(-0.08)},
        )
        self.assertEqual(r["validation"]["winner"], "candidate")
        # Cycling face corners must not reassign the photometric Jacobian.
        from operators.asset_feedback import refine

        def solve(faces):
            return refine(
                p,
                faces,
                p,
                views,
                {0: a, 1: np.roll(a, -12, 1)},
                regions={"all": np.ones(len(p))},
                pins=[90],
                limit=0.06,
            )[0]

        np.testing.assert_allclose(solve(f), solve(np.roll(f, 1, axis=1)), atol=1e-7)
        self.assertTrue(r["report"]["changed"] > 20)
        np.testing.assert_allclose(r["positions"][90], p[90])
        edges, sharp = _edges(p, f, 1.0)
        ids = np.unique(edges[sharp])
        np.testing.assert_allclose(r["positions"][ids], p[ids])
        self.assertEqual(
            pixel_gate(r["positions"], p, f, {2: view(-0.08)}, 0.095)["winner"], "base"
        )
        q = np.vstack([p, p * 2])
        xy, ids, _, _ = _buffer(q, np.vstack([f, f + len(p)]), views[0])
        self.assertLess(ids.max(), len(p))

    def test_fold(self):
        p = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1.0]])
        e, c = _edges(p, np.array([[0, 1, 2], [1, 0, 3]]), 1.0)
        self.assertTrue(c.all())
