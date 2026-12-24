"""The surface pass follows the camera and honours live occlusion."""

import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from operators.negative_resolve import Exposure, project, _raster
from operators.surface_imprint import enrich, focus_detail
from operators.shot_bridge import inverse_crop


class SurfaceTest(unittest.TestCase):
    def test_registered_crop(self):
        xy = np.float32([[0.0, 0.0, 0.0], [-1.0, 1.0, 0.0]])
        pts = project(xy, np.eye(4), (20, 40))
        np.testing.assert_allclose(pts, [[19.5, 9.5, 1.0], [-0.5, -0.5, 1.0]])
        crop = inverse_crop(40, 20, 0.5, (0.5, 0.5))
        projected = project(xy, np.eye(4), (20, 40), crop)
        np.testing.assert_allclose(projected[:, :2], (pts[:, :2] - [10.0, 5.0]) * 2)

    def test_perspective_weights(self):
        p = np.float32([[0, 0, 1], [4, 0, 2], [0, 4, 4]])
        tri = np.int32([[0, 1, 2]])
        v = np.eye(3, dtype="f")
        for fast in (True, False):
            d = np.full((5, 5), np.inf, "f")
            out = np.zeros((5, 5, 3), "f")
            tag = np.zeros((5, 5), "i")
            _raster(fast)(d, out, tag, p, tri, v, 1)
            np.testing.assert_allclose(out[1, 1], [8 / 11, 2 / 11, 1 / 11])
            self.assertAlmostEqual(d[1, 1], 16 / 11, places=5)
            self.assertEqual(tag[4, 4], 0)
            self.assertTrue(np.isinf(d[4, 4]))

    def test_moving_glove(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            records = {}
            for i in (0, 1):
                m = np.eye(4)
                if i == 1:
                    m[:2, :2] *= 0.5
                    m[3, 3] = 0.5
                records[str(i)] = dict(
                    motion=None, clip=m.tolist(), role="cover" if i else "cloth"
                )
                xyz = np.float32([[-1.0, -1.0, 0], [1.0, -1.0, 0], [0.0, 1.0, 0]])
                np.savez(
                    root / f"{i}.npz",
                    triangles=np.int32([[0, 1, 2]]),
                    rest=xyz,
                    normal=xyz,
                )
            frame = dict(shape=[10, 10], items=records)
            second = json.loads(json.dumps(frame))
            second["items"]["1"]["motion"] = "move.npy"
            np.save(root / "move.npy", np.float32(xyz + [3.0, 0.0, 0.0]))
            (root / "camera.json").write_text(json.dumps({0: frame, 1: second}))
            cam = Exposure(
                root, {"cloth": 2, "cover": 0}, lambda item, p, n, t: p[:, :2]
            )
            cover, _, d0 = cam.render(0)
            cloth, attr, d1 = cam.render(1)
            self.assertEqual(cover[5, 5], 0)
            self.assertEqual(cloth[5, 5], 2)
            self.assertEqual(d1[5, 5], 2 * d0[5, 5])
            np.testing.assert_allclose(attr[5, 5], [0.1, -0.1], atol=1e-5)

    def test_no_spill_or_defocus_at_focus(self):
        base = np.full((24, 32, 3), 110, np.uint8)
        tag = np.zeros((24, 32), "i")
        tag[4:21, 8:27] = 1
        fake = [np.full((10, 10, 4), 0.35, "f")] * 3
        result = enrich(base, tag, np.zeros((*tag.shape, 2), "f"), {"bronze": 1}, fake)
        self.assertTrue(np.array_equal(result[tag == 0], base[tag == 0]))
        self.assertFalse(np.array_equal(result, base))
        z = np.ones(tag.shape, "f")
        focused = focus_detail(base, result, z, (1.0, 75.0, 8.0, 36.0))
        np.testing.assert_array_equal(result, focused)
        blurred = focus_detail(base, result, z, (0.2, 75.0, 8.0, 36.0))
        self.assertTrue(np.array_equal(blurred[tag == 0], base[tag == 0]))
        with self.assertRaises(ValueError):
            focus_detail(base, result, z, (0.01, 75.0, 8.0, 36.0))


if __name__ == "__main__":
    unittest.main()
