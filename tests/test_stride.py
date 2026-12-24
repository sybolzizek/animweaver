import unittest
import numpy as np
from operators.stride import travel
from operators.tissue_contact import capped_volume, pack


class Traverse(unittest.TestCase):
    def test_stride(self):
        leg = np.array([[0.1, 0, 0.94], [0.145, -0.08, 0.5], [0.18, -0.04, 0.08]])
        legs = np.stack([leg, leg * [-1, 1, 1]])
        steps = [("L", 10, 22, 0.4, 0, 0.12), ("R", 25, 40, 0.22, 38, 0.17)]
        data = [travel(legs, m, range(1, 52), steps) for m in [0.06, 0.09]]
        self.assertLess(data[0]["feet"][-1, 0, 1], data[1]["feet"][-1, 0, 1])
        for plan in data:
            for j, s in enumerate("LR"):
                hip, knee, ankle = legs[j]
                thigh, shin, _ = plan["controls"][s]
                tip = (
                    plan["root"]
                    + plan["rotation"] @ (hip - plan["hip"])
                    + thigh @ (knee - hip)
                    + shin @ (ankle - knee)
                )
                np.testing.assert_allclose(tip, plan["feet"][:, j], atol=1e-6)
                planted = plan["active"][:, j]
                np.testing.assert_allclose(
                    np.diff(tip, axis=0)[planted[:-1] & planted[1:]], 0, atol=1e-6
                )
        with self.assertRaises(ValueError):
            travel(legs, 0.06, range(1, 52), steps[::-1])

    def test_open_rings(self):
        v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
        box = np.vstack((v, v + [0, 0, 2]))
        faces = []
        for i in range(4):
            j = (i + 1) % 4
            faces.extend([[i, j, i + 4], [j, j + 4, i + 4]])
        np.testing.assert_allclose(
            capped_volume(np.stack([box, box + 10, box * 2]), np.array(faces)),
            [2, 2, 16],
        )

    def test_packing(self):
        lines = {}
        sources = {}
        for side in (-1, 1):
            p = np.stack(
                [np.full(7, 0.03 * side), np.zeros(7), np.arange(7) * 0.02], axis=1
            )
            lines[side] = p, np.stack([p, p - [0.019 * side, 0, 0]])
            sources[side] = (p + [0, 0.018, 0], None, np.zeros(2))
        out, stats = pack(lines, sources)
        self.assertEqual(stats["pairs"], 1)
        self.assertGreater(stats["peak_mm"], 0)
        np.testing.assert_allclose(out[1][1][0], lines[1][0])
        self.assertGreater(out[1][1][1, 3, 0], lines[1][1][1, 3, 0])
        np.testing.assert_allclose(out[1][1][:, :, 0], -out[-1][1][:, :, 0])
