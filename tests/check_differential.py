import sys
import unittest
from pathlib import Path
import numpy as np
from scipy import sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators"))
from surface_edit.differential import differential, section_rows, surface_rows
from surface_edit.joint import solve_joint


class Tests(unittest.TestCase):
    def test_derivative(self):
        rng = np.random.default_rng(32)
        p = rng.normal(size=(9, 3))
        v = rng.normal(size=p.shape)
        B = sp.eye(9, format="csr")
        for k in ["normals", "curvatures"]:
            g = np.ones((3, 3))
            _, j = surface_rows(p, k, B, g, True)
            plus, minus = [
                surface_rows(p + s * 1e-6 * v, k, B, g, False)[0] for s in (1, -1)
            ]
            np.testing.assert_allclose(
                j @ v.ravel(), (plus - minus).ravel() / 2e-6, atol=1e-7
            )

    def test_section(self):
        p = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        f = np.array([[0, 1, 2], [0, 2, 3]])
        b = section_rows(
            p, [[0, 1], [1, 2], [2, 3], [3, 0], [2, 0]], [0.5, 0, 0], [1, 0, 0]
        )
        np.testing.assert_allclose((b @ p)[:, 0], 0.5)
        t = p.copy()
        t[2, 2] = 0.15
        eye = sp.eye(4, format="csr")
        n = differential(t[f], "normals")[0]
        k = differential((b @ t)[None, :, :], "curvatures")[0]
        r = solve_joint(
            p,
            f,
            sections=[(b, b @ t, 5)],
            curvatures=[(b, k, 1)],
            normals=[(eye[f.ravel()], n, 2)],
            pins=[0, 1, 3],
        )
        self.assertGreater(r["positions"][2, 2], 0.1)
        for name, x in r["report"]["initial_rms"].items():
            self.assertLess(r["report"]["final_rms"][name], x)

    def test_degenerate(self):
        for k in ["normals", "curvatures"]:
            with self.assertRaises(ValueError):
                differential(np.zeros((1, 3, 3)), k)
