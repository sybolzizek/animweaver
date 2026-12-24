"""A single clip drives contacts, muscle deformation, skin and garment attachments."""

import unittest
from importlib.util import find_spec

import numpy as np

from operators.full_body import Body
from operators.stance import pin_chain
from operators.muscle_volume import section_response, muscle_envelope
from operators.soft_motion import skin
from operators.layer_slip import layered_modes
from operators.wardrobe import fasten, relative_tracks, surface_socket
from operators.tailoring import Pattern


class MotionFlowTest(unittest.TestCase):
    def setUp(self):
        self.body = Body(
            {
                "root": (None, [0, 0, 0], None),
                "upper": ("root", [0, 0, 1], None),
                "passive": ("upper", [0, 0, 0.8], None),
                "lower": ("passive", [0.1, 0, 0.5], None),
                "end": ("lower", [0, 0, 0], None),
            },
            ["root", "upper", "lower", "end"],
        )
        self.q = np.tile(self.body.zero, (9, 1, 1))
        self.q[:, 0, 0] = np.linspace(0.03, 0.08, 9)
        self.q[:, 1, 2] = np.linspace(0.15, 0.42, 9)
        self.g = {
            "upper": np.linspace(0, 1, 9)[:, None] * [0.03, 0.01, 0.0],
            "lower": np.linspace(0, 1, 9)[:, None] * [0, -0.02, 0.01],
        }

    def test_shifted_markers_and_fitted_garment(self):
        bones = ["passive", "end", "upper"]
        transforms = self.body.transforms(self.q, bones, glides=self.g)
        np.testing.assert_array_equal(transforms[:, 0], transforms[:, 2])
        u, v = np.mgrid[0:3, 0:3]
        flat = np.stack([u, v], -1) * 0.03
        p = np.dstack([flat, u * 0 + 0.8])
        absolute = transforms[:, 0]
        fitted = p @ absolute[0, :3, :3].T + absolute[0, :3, 3]
        pat = Pattern()
        ids = pat.panel("front", flat, fitted)
        tracks = relative_tracks({"top": absolute})
        x, w, f, index = fasten(pat, {"top": ids[0]}, len(self.q), tracks)
        for i, q in enumerate(self.q):
            actor = self.body.shifted({k: d[i] for k, d in self.g.items()})
            ref = actor.evaluate(q, [("passive", pos, False) for pos in p[0]])
            np.testing.assert_allclose(x[i, index[ids[0]]], ref, atol=1e-8)
        np.testing.assert_array_equal(np.ptp(x[:, w == 0], axis=0), 0)
        grid = surface_socket(
            dict(xyz=x, faces=f, grid_front=index[ids]), "front", 0, 0.5
        )
        trim = relative_tracks({"trim": grid})["trim"]
        np.testing.assert_allclose(trim @ grid[0], grid, atol=1e-8)

    @unittest.skipUnless(find_spec("scipy"), "optional scipy")
    def test_pin_gliding_chain(self):
        target = np.array([0.02, 0, 0.07])
        q, err = pin_chain(
            self.body,
            self.q,
            ["upper", "lower", "end"],
            target,
            [0] + [1] * 8,
            glides=self.g,
        )
        r, h = self.body.forward(q, glides=self.g)
        np.testing.assert_array_equal(q[0], self.q[0])
        np.testing.assert_allclose(h[1:, -1] - target, 0, atol=1e-8)
        np.testing.assert_allclose(err, 0, atol=1e-8)
        np.testing.assert_allclose(
            r[:, -1], self.body.forward(self.q, glides=self.g)[0][:, -1], atol=1e-8
        )

    @unittest.skipUnless(find_spec("scipy"), "optional scipy")
    def test_pose_to_tissue_to_skin(self):
        self.q[:, 4, 1] = np.linspace(0, 1, 9)
        m = self.body.transforms(self.q, ["lower", "end"], glides=self.g)
        z = np.linspace(-0.18, 0.18, 21)
        w = np.column_stack([0.5 + z / 0.36, 0.5 - z / 0.36])
        p = np.column_stack([z * 0, z * 0 + 0.02, z])
        muscle = np.vstack([p, p * [1, -1, 1]])
        radial, track, _ = section_response(
            muscle, np.tile(w, (2, 1)), m, axis=[0, 0, 1]
        )
        n = np.tile([0, 1, 0], (len(z), 1))
        e = np.array([(i, i + 1) for i in range(len(z) - 1)])
        rest, modes = muscle_envelope(
            p, n, e, {"flex": (muscle, radial, track, 0.002, 1)}
        )
        layers, report = layered_modes(modes, n, e)
        self.assertGreater(report["rank"], 0)
        actual = skin(p + rest, m, w, modes=layers)
        self.assertGreater(abs(actual - skin(p + rest, m, w)).max(), 1e-6)
        for i, pose in enumerate(m):
            deformed = (
                p + rest + sum(delta * coeff[i] for delta, coeff in layers.values())
            )
            np.testing.assert_allclose(actual[i], skin(deformed, pose, w), atol=1e-8)
        with self.assertRaises(ValueError):
            skin(p, m[1:], w, modes=layers)
        with self.assertRaises(ValueError):
            self.body.transforms(self.q, glides={"passive": self.g["upper"]})
