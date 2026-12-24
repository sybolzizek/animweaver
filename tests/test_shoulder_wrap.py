"""Analytic shoulder tests independent of the production libraries."""

import unittest

import numpy as np
from operators.shoulder_wrap import fit
from operators.surface_panels import grid


def fixture():
    points = []
    triangles = []
    slots = []
    for slot, center, width, radius in (
        (2, 0.58, 0.40, 0.55),
        (8, 0.49, 0.13, 0.56),
        (0, 0.6, 0.085, 0.59),
    ):
        for side in (1, -1):
            p, t = grid(
                np.linspace(center - width, center + width, 11),
                np.linspace(-1.6, 1.6, 49),
            )
            x, a = p[:, :2].T
            triangles.append((t if side > 0 else t[:, ::-1]) + sum(map(len, points)))
            points.append(np.c_[side * x, radius * np.sin(a), radius * np.cos(a)])
            slots.append(np.full(len(t), slot))
    return (
        np.vstack(points),
        np.vstack(triangles),
        np.concatenate(slots),
        np.array([[-1.0, 0, 0.25], [1.0, 0, 0.25]]),
    )


class ShoulderWrap(unittest.TestCase):
    def test_topology_and_skin(self):
        p, t, s, joints = fixture()
        rest, x, f, material, ids, bary, delta = fit(p, t, s, joints)
        skin = np.unique(t[s == 2])
        np.testing.assert_array_equal(rest[skin], p[skin])
        self.assertTrue(np.isin(ids, skin).all())
        np.testing.assert_allclose(bary.sum(1), 1)
        self.assertGreaterEqual(bary.min(), -1e-7)
        self.assertGreater(delta[:, 2].min(), 0)
        self.assertEqual(set(material), {0, 1})
        edges = np.sort(np.c_[f.ravel(), np.roll(f, -1, axis=1).ravel()], axis=1)
        np.testing.assert_array_equal(
            np.unique(edges, axis=0, return_counts=True)[1], 2
        )
        self.assertTrue(np.isfinite(x).all())

    def test_attachment_under_motion(self):
        p, t, s, joints = fixture()
        _, x, _, _, ids, bary, delta = fit(p, t, s, joints)
        angle = 0.86
        c, v = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, 0, -v], [0, 1, 0], [v, 0, c]])

        def posed(y):
            return y @ rotation + np.array([0.1, -0.12, 0.21])

        # Follow the exact tangent basis used in Geometry Nodes.
        a, b, c = posed(p)[ids].transpose(1, 0, 2)
        u = b - a
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        n = np.cross(u, c - a)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        frame = np.stack((u, np.cross(n, u), n), 1)
        result = np.einsum("ijk,ij->ik", posed(p)[ids], bary) + np.einsum(
            "ijk,ij->ik", frame, delta
        )
        np.testing.assert_allclose(result, posed(x), atol=1e-10)

    def test_open_shoulders_fail_before_install(self):
        p, t, s, joints = fixture()
        keep = (s != 2) | (p[t[:, 0], 0] < 0)
        with self.assertRaisesRegex(ValueError, "Open shoulder chart"):
            fit(p, t[keep], s[keep], joints)
