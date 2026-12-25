"""Off-line camera gates. Tiny synthetic passes exercise failure cases without Blender."""

import unittest
import json
from unittest.mock import patch
import numpy as np
from operators.surface_edit import (
    review_frame,
    choose_final,
    propose_response,
    review_take,
)


def render(level=80):
    y, x = np.mgrid[:96, :96].astype("f")
    rgb = np.full((96, 96, 3), level, np.uint8)
    return rgb, {
        "Object Index": np.ones((96, 96, 1), "f"),
        "Position": np.dstack((x, y, x * 0)) * 0.001,
        "UV": np.dstack((x, y)) * 0.01,
        "Normal": np.dstack((x * 0, x * 0, x * 0 + 1)),
        "Glossy": np.full_like(rgb, 0.20, dtype="f"),
        "Diffuse": np.full_like(rgb, 0.30, dtype="f"),
    }


rules = {
    "panel": dict(
        index=1, texture=True, targets=dict(luma=(0.45, 0.55), spec_share=(0.30, 0.50))
    )
}


class Response(unittest.TestCase):
    def test_local_veto_outweighs_average_and_next_valid_take_wins(self):
        a, b, c = render(), render(124), render(108)
        bad = render(124)
        bad[0][32:64, 32:64] = 8

        def observe(frame):
            return review_frame(frame, rules, anchor=a, tile=32)

        winner, reasons = choose_final(
            dict(
                control=dict(front=observe(a), side=observe(a)),
                bright=dict(front=observe(b), side=observe(bad)),
                safe=dict(front=observe(c), side=observe(c)),
            )
        )
        self.assertEqual(winner, "safe")
        self.assertEqual(reasons["bright"]["veto"], [["side", "panel", "shadow"]])
        self.assertEqual(
            observe(bad)["panel"]["issues"]["shadow"]["box"], [32, 32, 64, 64]
        )
        self.assertGreater(reasons["bright"]["gain"], reasons["safe"]["gain"])

    def test_visible_fabric_uses_world_uv_not_foreshortening(self):
        a, b = render(), render()
        b[1]["Position"][:, :, 0] *= 0.33
        b[1]["UV"][:, :, 0] *= 0.33
        q = review_frame(b, rules, anchor=a)["panel"]
        self.assertAlmostEqual(q["metrics"]["uv_p95"], 1.0, places=4)
        self.assertFalse(q["veto"])
        b[1]["UV"][:, :, 0] *= 0.21
        self.assertIn("stretch", review_frame(b, rules, anchor=a)["panel"]["veto"])
        b[1]["UV"][:] = 0
        self.assertIn("no_uv", review_frame(b, rules, anchor=a)["panel"]["veto"])

    def test_exposed_surface_island_and_intended_cover_only(self):
        rules = {"inner": dict(index=1, under=2, max_island=128)}
        a, b, c = render(), render(), render()
        for _, parts in (a, b, c):
            parts["Object Index"][:, 32:] = 2
        a[1]["Object Index"][52:62, 52:62] = 1
        c[1]["Object Index"][52:62, 52:62] = 3

        def observe(frame):
            return review_frame(frame, rules, anchor=a, tile=16)["inner"]

        windows = observe(a)["metrics"]["windows"]
        self.assertEqual([w["pixels"] for w in windows], [100])
        self.assertEqual(windows[0]["box"], [52, 52, 62, 62])
        self.assertLessEqual(len(windows[0]["world"]), 32)
        self.assertEqual(observe(b)["veto"], [])
        self.assertIn("occlusion", observe(c)["veto"])
        b[1]["Object Index"][62:68, 62:68] = 1
        self.assertIn("new_window", observe(b)["veto"])
        b[1]["Object Index"][62:68, 62:] = 1
        self.assertFalse(observe(b)["metrics"]["windows"])

    def test_growing_hole_is_not_a_repair(self):
        a, b = render(), render()
        for _, p in (a, b):
            p["Object Index"][:, 32:] = 2
        a[1]["Object Index"][50:53, 50:53] = 1
        b[1]["Object Index"][49:54, 49:54] = 1
        specs = {"skin": dict(index=1, under=2, max_island=16)}
        bad = review_frame(b, specs, anchor=a)
        self.assertIn("unverified_cover", bad["skin"]["veto"])
        self.assertEqual(
            choose_final(
                dict(source=dict(A=review_frame(a, specs)), candidate=dict(A=bad))
            )[0],
            "source",
        )

    def test_missing_region_and_invalid_frame(self):
        a, b = render(), render()
        b[1]["Object Index"][:] = 0
        self.assertIn("missing", review_frame(b, rules, anchor=a)["panel"]["veto"])
        b[1]["Glossy"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            review_frame(b, rules)
        with self.assertRaises(ValueError):
            review_take(dict(a=dict(front=()), b=dict(side=())), rules)
        with self.assertRaises(ValueError):
            review_frame(a, dict(absent=dict(index=7)))

    def test_normal_and_clipping(self):
        a, b = render(), render(255)
        b[1]["Normal"] *= -1
        self.assertEqual(
            set(review_frame(b, rules, anchor=a)["panel"]["veto"]),
            {"normal", "clipping"},
        )

    def test_visibility_feedback_and_reversible_isolation(self):
        from operators.look_ladder import isolate_revisions
        from operators.surface_edit.render_gate import occluding_layers

        a, b = render(), render()
        b[1]["Object Index"][:48] = 3
        v = review_frame(b, rules, anchor=a, tile=16)
        self.assertEqual(occluding_layers({"camera": v}), [3])
        issue = v["panel"]["issues"]["occlusion"]
        self.assertEqual(set(issue["world"]), {1, 3})
        self.assertEqual(issue["owners"][0]["index"], 3)
        carrier = type("Carrier", (), {"pass_index": 3, "hide_render": False})
        base, candidate = carrier(), carrier()
        base.hide_render = True
        with self.assertRaises(RuntimeError):
            with isolate_revisions({3: ([base], [candidate])}, [3]):
                self.assertFalse(base.hide_render)
                self.assertTrue(candidate.hide_render)
                raise RuntimeError("render cancelled")
        self.assertTrue(base.hide_render)
        self.assertFalse(candidate.hide_render)

    def test_joint_proposal_and_cameras(self):
        a, b = render(3), render(128)
        views = dict(front=review_frame(a, rules), side=review_frame(a, rules))
        self.assertEqual(propose_response(views, rules), {"panel": {"diffuse": 1.65}})
        with patch(
            "operators.surface_edit.render_gate.read_final", side_effect=[a, b, a, b]
        ):
            result = review_take(
                dict(base=dict(front=(), side=()), fixed=dict(front=(), side=())), rules
            )
        self.assertEqual(result["winner"], "fixed")
        self.assertEqual(result["proposal"], {})
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
