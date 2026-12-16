import unittest
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators"))
from surface_edit.sliding import NoVisibleEdge, sliding_edges
from surface_edit.joint import solve_joint


def camera(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, -s, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])


def sphere():
    t = np.arange(96) + 0.5
    y = 1 - 2 * t / 96
    r = np.sqrt(1 - y * y)
    p = np.c_[r * np.cos(t * 2.4), y, r * np.sin(t * 2.4)]
    hull = ConvexHull(p)
    f = hull.simplices.copy()
    a, b, c = p[f].transpose(1, 0, 2)
    rev = (np.cross(b - a, c - a) * a).sum(1) < 0
    f[rev] = f[rev, ::-1]
    return p, f


def goal(p, a):
    q = p @ camera(a)[:2, :3].T
    h = q[ConvexHull(q).vertices]
    return (h + np.roll(h, 1, axis=0)) / 2


class TestSliding(unittest.TestCase):
    def test_rotating_edge_jacobian(self):
        p = np.array([[0.0, 0, 0], [2.0, 0, 1], [0, 2.0, 0]])
        for m in (
            camera(0),
            np.array([[2.0, 0, 0, 0], [0, 2.0, 0, 0], [0, 0, 1.0, 2.0]]),
        ):

            def evaluate(v):
                return sliding_edges(
                    v, [[0, 1, 2]], m, [[0.5, -0.6]], candidates=[0, 1]
                )

            _, _, a, b = evaluate(p)
            eps = 1e-6
            numeric = [
                (evaluate(p + d)[0][0] - evaluate(p - d)[0][0]) / (2 * eps)
                for d in (np.eye(9)[:6] * eps).reshape(-1, 3, 3)
            ]
            np.testing.assert_allclose(
                np.hstack((a[0], b[0])), np.array(numeric).T, atol=1e-8
            )

    def test_depth(self):
        p = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], float)
        f = np.array([[0, 1, 2], [3, 4, 5]])
        for m, z in [
            (camera(0), 1),
            (np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 3]]), -1),
        ]:
            with self.assertRaises(NoVisibleEdge):
                sliding_edges(
                    np.vstack([p, p * 3 + [0, 0, z]]),
                    f,
                    m,
                    [[0, 0]],
                    candidates=[0, 1, 2],
                )

    def test_slide(self):
        p = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], float)
        e, pair, a, b = sliding_edges(p, [[0, 1, 2]], camera(0), [[0.5, 0.2]])
        np.testing.assert_allclose(e, [[0, -0.2]])
        np.testing.assert_allclose([a[0, 1, 1], b[0, 1, 1]], [-0.75, -0.25])

    def test_deform(self):
        p, f = sphere()
        target = p * [1.12, 1.06, 1.09]
        views = [
            dict(camera=camera(a), sliding=goal(target, a), weight=10, boundary=False)
            for a in (0, 1.57)
        ]

        def score(q):
            err, pairs, *_ = sliding_edges(
                q, f, camera(0.74), goal(target, 0.74), boundary=False
            )
            return np.linalg.norm(err, axis=1).mean(), pairs

        fit = solve_joint(p, f, views=views, iterations=10)
        x, i = score(p)
        y, j = score(fit["positions"])
        print("held-out", x, y, "changed", np.any(i != j, axis=1).sum(), len(i))
        self.assertLess(y, x)
        self.assertTrue(np.any(i != j))
        self.assertTrue(np.all(np.diff(fit["report"]["loss"]) < 0))

    def test_far_target(self):
        p, f = sphere()
        fit = solve_joint(
            p, f, views=[dict(camera=camera(0), sliding=[[50, 50]], max_distance=0.2)]
        )
        np.testing.assert_allclose(fit["positions"], p, atol=1e-9)
