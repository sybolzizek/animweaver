"""Frame invariance, motion separation and transport across a small registered skin."""

import unittest
from importlib.util import find_spec
import numpy as np

from operators.layer_slip import layered_driver, layered_modes
from operators.muscle_volume import section_response


@unittest.skipUnless(find_spec("scipy"), "optional scipy")
class Tissue(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[0.0, 0.0, 0.0], [0.1, 0, 0], [0.1, 0.1, 0], [0, 0.1, 0]])
        self.e = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
        self.n = np.tile([0.0, 0.0, 1.0], (4, 1))
        self.rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        self.x = np.array([2.0, 3.0, 0.2])

    def test_embedded_samples_follow_the_rigid_frame(self):
        from operators.tissue_transfer import transplant

        fit = transplant(self.p, self.p @ self.rot.T + self.x, self.e)
        v = self.p + [0, 0, -0.01]
        np.testing.assert_allclose(fit(v), v @ self.rot.T + self.x, atol=1e-10)

    def test_no_double_motion(self):
        from operators.tissue_transfer import pull_field

        line = np.array([[0.0, 0.0, 0.0], [0.05, 0.015, 0], [0.1, 0, 0]])
        curves = np.array([line, line @ self.rot.T + self.x])
        skin = np.array([self.p, self.p @ self.rot.T + self.x])
        rot = np.repeat(np.array([np.eye(3), self.rot])[:, None], 4, 1)
        np.testing.assert_allclose(pull_field(line, curves, skin, rot), 0, atol=1e-10)
        curves[1, -1, 1] += 0.01
        d = pull_field(line, curves, skin, rot)
        np.testing.assert_allclose(d[1, 1], [0.01, 0, 0], atol=1e-10)
        np.testing.assert_allclose(d[1, 0], 0, atol=1e-10)

    def test_consistent_modes(self):
        d = np.zeros_like(self.p)
        d[1:3] = [0.002, 0.003, 0.005]
        t = np.array([0.0, 0.4, 1.0, 0.8, 0.2, 0.0])
        a, _ = layered_modes({"x": (d, t)}, self.n, self.e)
        b, _ = layered_driver(
            t[:, None, None] * d[None, 1:3], np.array([1, 2]), self.n, self.e
        )

        def reconstruct(modes):
            return sum(v[None] * w[:, None, None] for v, w in modes.values())

        np.testing.assert_allclose(reconstruct(a), reconstruct(b), atol=1e-10)
        for ids in ([0, 0], [-1, 0], [1, 4], [1.1, 2.0]):
            with self.assertRaises(ValueError):
                layered_driver(np.zeros((4, 2, 3)), ids, self.n, self.e)

    def test_attachment_travel_and_section_sign(self):
        x, a = np.mgrid[0:0.2:30j, 0 : 2 * np.pi : 16j]
        pts = np.stack([x, 0.02 * np.cos(a), 0.02 * np.sin(a)], -1).reshape(-1, 3)
        w = np.stack([1 - x / 0.2, x / 0.2], -1).reshape(-1, 2)
        mat = np.tile(np.eye(4), (3, 2, 1, 1))
        mat[:, 1, 0, 3] = [0.0, 0.05, -0.04]
        _, track, length, line, curves = section_response(
            pts, w, mat, return_lines=True
        )
        np.testing.assert_allclose(line, curves[0], atol=1e-12)
        np.testing.assert_allclose(length / length[0], [1, 1.25, 0.8])
        np.testing.assert_allclose(
            track, [0, 1 / np.sqrt(1.25) - 1, 1 / np.sqrt(0.8) - 1], atol=1e-10
        )

    def test_tension_ignores_compression_and_pinned_vertices(self):
        from operators.tissue_transfer import tension_modes

        line = self.p[:2]
        field, drive = tension_modes(
            {"a": np.array([1.0, 1.0, 0.0, 0.0])},
            {"a": (line, np.stack([line, line * 0.8, line * 1.4]))},
            self.e,
        )
        np.testing.assert_allclose(
            drive.T @ field, [[0] * 4, [0] * 4, [1.0, 1.0, 0.0, 0.0]], atol=1e-10
        )

    def test_surface_guard(self):
        from operators.tissue_rig import unsafe_faces

        tri = np.array([[0, 1, 2], [0, 2, 3]])
        np.testing.assert_array_equal(
            unsafe_faces(self.p, self.p + 1.0, tri), [False, False]
        )
        for s in (-1.0, 0.2, 3.0):
            v = self.p.copy()
            v[1] *= s
            np.testing.assert_array_equal(unsafe_faces(self.p, v, tri), [True, False])

    def test_overlap_budget(self):
        from operators.muscle_volume import muscle_envelope

        src = (self.p, self.n * 0.01, np.array([0.0, 1.0]), 0.0, np.ones(4))
        _, _, budget = muscle_envelope(
            self.p, self.n, self.e, dict(a=src, b=src), return_support=True
        )
        np.testing.assert_allclose(budget["a"], 0.5)
        np.testing.assert_allclose(budget["a"] + budget["b"], 1.0)


if __name__ == "__main__":
    unittest.main()
