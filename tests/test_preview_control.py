import os
import unittest
import numpy as np
from operators.preview_control import sample_path, predict
from operators.tool_path import carry_path


class TestPreviewControl(unittest.TestCase):
    def test_events(self):
        ctrl = [[0, 0, 0], [1, -1, 2], [2, 1, 3]]
        t = [0, 0.4, 1.0]
        p, r = sample_path(
            t,
            ctrl,
            [0, 0.2, 0.5],
            pace=2,
            attack=1.5,
            orientations=[[0, 0, 0, 1], [0, 0, 1, 0], [0, 0, 0, -1]],
        )
        np.testing.assert_allclose(p, ctrl, atol=1e-9)
        np.testing.assert_allclose(np.linalg.det(r), 1.0)

    def test_preview(self):
        ref = np.zeros((36, 3))
        base = np.zeros((36, 2))
        base[16:, 0] = 0.09

        def model(q):
            return q[:, None, :] + [0, 0, 1.0]

        a = predict(ref, model, [65], base, [0.08] * 3)
        self.assertGreater(np.linalg.norm(a[9:15, 0]), 1.0e-4)
        self.assertLess(abs(a[-1, 0] - 0.09), 0.09)
        np.testing.assert_allclose(a[:, 1], 0, atol=1e-6)
        np.testing.assert_allclose(
            predict(ref, model, [65], base * 0, [0.08] * 3), ref, atol=1e-8
        )

    def test_invalid(self):
        with self.assertRaises(ValueError):
            sample_path([0, 0], [0, 1], [0])
        with self.assertRaises(ValueError):
            carry_path(None, None, times=[], controls=[], steps=[], mass=-1)


class RigIntegration(unittest.TestCase):
    def test_world_track_and_mass(self):
        from pathlib import Path
        from operators.mh_core import body_mix
        from contextlib import redirect_stdout
        import io

        root = Path(os.environ["ANIMWEAVER_TEST_KINETIC_ASSETS"]) if "ANIMWEAVER_TEST_KINETIC_ASSETS" in os.environ else Path(__file__).resolve().parents[3] / "experiments/kinetic-assets"
        if not root.is_dir():
            self.skipTest("optional MakeHuman core not installed")

        def run(**opts):
            with redirect_stdout(io.StringIO()):
                return carry_path(
                    root,
                    body_mix(root, muscle=0, weight=0, female=0, senior=0),
                    times=[0, 0.55, 1.05, 1.65, 2.0],
                    controls=[
                        [0, 0, -0.1, q, 0.10, 0, 0.39, 0.32, q, 0]
                        for q in (0, -0.32, 0.43, 0, 0)
                    ],
                    steps=[],
                    **opts,
                )

        baseline = run()
        heavy = run(mass=6.0)
        expressive = run(amplitude=0.8, lead=0.13, attack=1.4, brake=1.2)
        for take in (heavy, expressive):
            self.assertGreater(np.max(abs(take["solved"] - baseline["solved"])), 0.001)
            self.assertGreaterEqual(take["margin"].min(), 0.0)
        target = run(
            world_path=(
                [0, 1, 2],
                [[0, -0.37, 1.08], [0, -0.43, 1.19], [0, -0.37, 1.08]],
                [[0, 0, 0, 1]] * 3,
            )
        )
        self.assertLess(target["residual"].max(), 1.0e-6)
        self.assertLess(target["path_error"].max(), 1.0e-6)
        np.testing.assert_allclose(target["tool"][24], [0, -0.43, 1.19], atol=1.0e-6)
