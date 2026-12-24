import unittest
from importlib.util import find_spec
import numpy as np
from operators.asset_reference import build


class Reference(unittest.TestCase):
    @unittest.skipUnless(
        find_spec("pymeshlab") and find_spec("xatlas"), "optional mesh tools"
    )
    def test_sphere(self):
        y, x = (np.indices((65, 65)) - 32) / 24
        z = np.sqrt(np.maximum(0, 1 - x * x - y * y))
        passes = []
        for sign in (1, -1):
            for basis in (
                np.roll(np.eye(3), [0], axis=0),
                np.roll(np.eye(3), 1, axis=0),
                np.roll(np.eye(3), 2, axis=0),
            ):
                camera = np.c_[basis[:2] * np.array([[24], [sign * 24]]), [32, 32]]
                passes.append(
                    dict(
                        camera=camera,
                        depth=z,
                        normal=np.dstack([x, y, -z]),
                        mask=z > 0,
                        channels=np.broadcast_to(
                            [0.35, 0.21, 0.19, 0.52, 0.28, 0, 0, 0], (*x.shape, 8)
                        ),
                    )
                )
        result = build(
            passes,
            [-1.3] * 3,
            [1.3] * 3,
            jump=0.2,
            resolution=32,
            faces=600,
            size=128,
            tolerance=0.13,
        )
        self.assertGreater(result["report"]["fraction"], 0.8)
        self.assertEqual(result["channels"].shape, (128, 128, 8))
        self.assertTrue(np.isfinite(result["normal"]).all())
