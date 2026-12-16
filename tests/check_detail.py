from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators"))
from surface_edit import transfer_detail, lift_cage, inspect_surface


def grid(n):
    x, y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    p = np.stack((x.ravel(), y.ravel(), np.zeros(n * n)), 1)
    i = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    return p, np.vstack(
        [np.stack((i, i + 1, i + n + 1), 1), np.stack((i, i + n + 1, i + n), 1)]
    )


class TestDetail(unittest.TestCase):
    def test_rotation(self):
        p, f = grid(15)
        rot = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])
        high = p + 0.018 * np.cos(13 * p + 1)
        q = p @ rot + [2, 3, 4]
        result = transfer_detail(p, high, q, f, scales=[0.09, 0.32])
        np.testing.assert_allclose(
            result["positions"], high @ rot + [2, 3, 4], atol=1e-10
        )

    def test_bend(self):
        p, f = grid(31)
        x, y, z = p.T
        q = np.stack([np.sin(x), y, 1 - np.cos(x)], 1)
        r = transfer_detail(p, p + [0, 0, 0.03], q, f)
        normal = np.stack([-np.sin(x), z, np.cos(x)], 1)
        cosines = (r["offset"] * normal).sum(1) / 0.03
        self.assertGreater(cosines.min(), 0.998)

    def test_masks(self):
        p, f = grid(9)
        high = p + np.cos(p * 9) * 0.1
        mask = (p[:, 0] > 0).astype(float)
        fine = transfer_detail(p, high, p, f, scales=[0.25], gains=[1, 0], mask=mask)
        coarse = transfer_detail(p, high, p, f, scales=[0.25], gains=[0, 1], mask=mask)
        np.testing.assert_allclose(
            fine["offset"] + coarse["offset"], mask[:, None] * (high - p), atol=1e-10
        )
        with self.assertRaises(ValueError):
            transfer_detail(p, high, p, f, scales=[0.3, 0.1])

    def test_lift(self):
        p, f = grid(2)
        q = lift_cage(p, f, [0, 1], [[0.5, 0, 0.5], [0, 0.5, 0.5]])
        np.testing.assert_allclose(q, [[0, 0, 0], [0, 1, 0]])
        with self.assertRaises(ValueError):
            lift_cage(p, f, [0], [[0.1, 0.1, 0]])

    def test_fields(self):
        p, f = grid(4)
        r = inspect_surface(p, p * [1.2, 0.75, 1], f, return_fields=True)
        for key, value in [
            ("area_ratio", 0.9),
            ("stretch_max", 1.2),
            ("stretch_min", 0.75),
            ("normal_dot", 1),
        ]:
            np.testing.assert_allclose(r["fields"][key], value)


if __name__ == "__main__":
    unittest.main()
