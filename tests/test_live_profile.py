"""Regression tests for posed socket colour, garment bind space and armature motion."""

from types import SimpleNamespace
import unittest
import numpy as np
from operators.arm_profile import radial_fields
from operators.bound_motion import plan_step, reachable_arc
from operators.jaw_envelope import projection_return, envelope
from operators.wardrobe_balance import rest_change


class Buffer:
    def __init__(self, a):
        self.data = a.copy()

    def __len__(self):
        return len(self.data)

    def foreach_get(self, key, out):
        out[:] = self.data.ravel()

    def foreach_set(self, key, out):
        self.data[:] = out.reshape(self.data.shape)


class Identity:
    def inverted(self):
        return self

    def __matmul__(self, other):
        return self

    def __array__(self, dtype=None, copy=None):
        return np.eye(4, dtype=dtype)


class Assembly(unittest.TestCase):
    def test_rest_fit_uses_basis_not_stale_vertices(self):
        p = np.arange(18, dtype="f").reshape(6, 3)
        b = SimpleNamespace(data=Buffer(p))
        k = SimpleNamespace(data=Buffer(p + 0.25))
        mesh = SimpleNamespace(
            vertices=Buffer(p - 18),
            users=1,
            update=lambda: None,
            shape_keys=SimpleNamespace(reference_key=b, key_blocks=[b, k]),
        )
        obj = SimpleNamespace(data=mesh, matrix_world=Identity())
        rest_change(obj, obj, lambda q: q + [2, 1, -2])
        np.testing.assert_allclose(mesh.vertices.data, p + [2, 1, -2])
        np.testing.assert_allclose(b.data.data, mesh.vertices.data)
        np.testing.assert_allclose(k.data.data - b.data.data, 0.25)

    def test_socket_is_scale_invariant(self):
        points = np.array(
            [
                [-0.5, 0, 1],
                [0.5, 0, 1],
                [0, -0.44, 0],
                [0.45, -0.05, -0.45],
                [0, 0.07, -0.8],
            ]
        )
        eyes = np.arange(5) < 2
        mouth = np.arange(5) == 2
        a = projection_return(points, eyes=eyes, mouth=mouth)
        b = projection_return(points * 132 + 4, eyes=eyes, mouth=mouth)
        np.testing.assert_allclose(a, b)
        np.testing.assert_allclose(a[:3], 0)
        self.assertGreater(a[3], 0.8)
        self.assertAlmostEqual(a[4], 1)

    def test_envelope_retains_lips_eyes_and_open_edges(self):
        nx, ny = 19, 29
        x, z = np.meshgrid(np.linspace(-0.9, 0.9, nx), np.linspace(-1, 1.8, ny))
        p = np.column_stack([x.ravel(), (0.5 * x * x - 0.39).ravel(), z.ravel()])
        v = np.arange(nx * ny).reshape(ny, nx)
        i = v[:-1, :-1].ravel()
        faces = np.vstack([np.c_[i, i + 1, i + nx], np.c_[i + nx, i + 1, i + nx + 1]])
        edges = np.unique(
            np.sort(
                np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]),
                axis=1,
            ),
            axis=0,
        )
        eyes = (abs(abs(p[:, 0]) - 0.5) < 0.04) & (abs(p[:, 2] - 1) < 0.03)
        mouth = (abs(p[:, 0]) < 0.21) & (abs(p[:, 2]) < 0.04)
        fixed = eyes | mouth
        q = envelope(p, faces, edges, eyes=eyes, mouth=mouth, fixed=fixed)
        self.assertTrue(np.isfinite(q).all())
        self.assertGreater(np.max(abs(p - q)), 0.01)
        np.testing.assert_allclose(q[fixed], p[fixed])
        np.testing.assert_allclose(q[v[0]], p[v[0]])

    def test_load_is_local_to_the_arm(self):
        rng = np.random.default_rng(20)
        p = rng.normal(0, 0.11, (200, 3))
        p[:, 2] = np.linspace(0, -1, 200)
        w = np.zeros((len(p), 2))
        w[:175, 0] = 1
        neutral, active = radial_fields(
            p, w, [[0, 0, 0], [0, 0, -1], [0, -1, -1]], (1, 0, 0)
        )
        for a in (neutral, active):
            self.assertGreater(np.max(abs(a)), 0.002)
            np.testing.assert_allclose(a[175:], 0.0)

    def test_compact_landing_keeps_support(self):
        hips = [[0, 0, 0.91], [1.3, 0.01, 0.91]]
        feet = np.array(
            [
                [[0.17, 0.08, 0.08], [-0.17, -0.08, 0.08]],
                [[1.5, 0.1, 0.08], [1.15, -0.1, 0.08]],
            ]
        )
        b = (0, 14, 21, 41)

        def run(value):
            plan = plan_step(0, 41, hips, feet, 0, b, compact=value, collection=value)
            off = {f: np.array([[0.08, 0, 0], [-0.08, 0, 0]]) for f in range(42)}
            q = reachable_arc(plan, off, np.array([0.85, 0.85]), b)
            for f, _, root, legs, *_ in q:
                a, c = [l[0] for l in legs]
                if f <= 14:
                    np.testing.assert_allclose(c, feet[0, 1])
                if f >= 21:
                    np.testing.assert_allclose(a, feet[1, 0])
                self.assertLess(
                    np.linalg.norm(np.array([a, c]) - root - off[f], axis=1).max(),
                    0.85001,
                )
            return max(np.linalg.norm(j[3][1][0] - j[3][0][0]) for j in q)

        self.assertLess(run(0.95), run(0))
        with self.assertRaises(ValueError):
            list(plan_step(0, 41, hips, feet, 0, b, collection=1.1))
