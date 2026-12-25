"""Python-only regression tests for inserts, exposure mattes and two-depth shots."""

import sys
from pathlib import Path
import unittest
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.shot_bridge import coverage_interval, protect_top, two_depth_gate
from operators.exposure_trail import ExposureTrail
from operators.shot_clock import (
    segments, retime_rain, take_samples, sample_window, set_source_time,
)


class TimelineChecks(unittest.TestCase):
    def test_display_clock(self):
        forward = take_samples(254, 277, 83, ease=(.06, .24))
        self.assertEqual((forward[0], forward[-1], len(forward)), (254, 277, 83))
        steps = np.diff(forward)
        self.assertTrue(np.all(steps > 0))
        self.assertLess(steps[0], steps[20])
        self.assertLess(steps[-1], steps[20])
        np.testing.assert_allclose(forward, take_samples(277, 254, 83, ease=(.24,.06))[::-1])
        self.assertEqual(take_samples(0, 3, 1), (0,))
        self.assertEqual(take_samples(4, 4, 3), (4, 4, 4))
        self.assertEqual(take_samples(1, 2, 3), (1, 1.5, 2))
        self.assertEqual(take_samples(2, 3, 2, ease=(0,1)), (2, 3))
        with self.assertRaises(ValueError):
            take_samples(0, 1, 0)
        for ramp in ((-.1, 0), (.6, .6), (float("inf"), 0)):
            with self.assertRaises(ValueError):
                take_samples(0, 1, 2, ease=ramp)
        seen = []
        scene = SimpleNamespace(frame_set=lambda f, *, subframe: seen.append((f, subframe)))
        set_source_time(scene, -.25)
        self.assertEqual(seen, [(-1, .75)])

    def test_source_crop_track(self):
        track = {"101":[611,352,512], "99":[607,350,520]}
        self.assertEqual(sample_window(track, 99.5), (608,350.5,518))
        self.assertEqual(sample_window(track, 101), (611,352,512))
        with self.assertRaises(ValueError):
            sample_window(track, 101.01)
        with self.assertRaises(ValueError):
            sample_window({**track, 101: [100,200,300]}, 100)
        with self.assertRaises(ValueError):
            sample_window({1:[40,40,0]}, 1)

    def test_available_handles(self):
        self.assertEqual(coverage_interval((20, 50), (26, 48), (24, 51)), (26, 50))
        self.assertEqual(coverage_interval((20, 50), (26, 48), (24, 49)), (26, 48))
        self.assertEqual(coverage_interval((20, 50), (21, 47), (20, 62)), (20, 47))
        with self.assertRaises(ValueError):
            coverage_interval((20, 50), (21, 47), (22, 48))

    def test_shifting(self):
        gate = (1400, 600)
        cam = SimpleNamespace(sensor_fit="HORIZONTAL", shift_y=0)
        protect_top(cam, gate, 0.06, 0.23, softness=0)
        self.assertAlmostEqual(0.06 + cam.shift_y * gate[0] / gate[1], 0.23)
        self.assertEqual(protect_top(cam, gate, 0.51, 0.23, softness=0), 0)

    def test_depth(self):
        gate = (1280, 720)
        z, shift, lens = two_depth_gate(1.4, 1.6, 2.1, 1.2, 1.1, gate)
        for depth, h, expected in ((1.2, 1.6, 0.23), (2.1, 1.4, 0.56)):
            self.assertAlmostEqual(
                0.5 + gate[0] / gate[1] * (shift + lens * (z - h) / (36 * depth)),
                expected,
            )
        with self.assertRaises(ValueError):
            two_depth_gate(0, 0, 1, 1, 2, gate)

    def test_clock(self):
        marks = [(7, 0.125), (15, 1.0)]
        self.assertTrue(segments(marks).startswith("(frame"))
        fc = SimpleNamespace(
            data_path="location",
            array_index=1,
            driver=SimpleNamespace(expression="frame%4"),
        )

        class Prop(dict):
            pass

        ob = Prop(aw_part="rain")
        ob.hide_render = False
        ob.animation_data = SimpleNamespace(drivers=[fc])
        scene = SimpleNamespace(objects=[ob])
        self.assertEqual(retime_rain(scene, marks), 1)
        once = fc.driver.expression
        retime_rain(scene, marks)
        self.assertEqual(fc.driver.expression, once)
        retime_rain(scene, [(2, 1)])
        self.assertNotIn("0.875", fc.driver.expression)
        with self.assertRaises(ValueError):
            segments([(3, 0.5), (3, 1.0)])

    def test_front_occludes(self):
        trail = ExposureTrail([[255, 45, 25], [35, 237, 91]], lifetime=6)
        image = np.full((48, 112, 3), 60, dtype="uint8")
        matte = np.zeros(image.shape[:2], "uint8")
        matte[12:31, 11:29] = 255
        trail.expose(2, image, matte)
        trail.expose(4, image, np.roll(matte, 14, axis=1))
        echo = trail.over(4, image)
        np.testing.assert_array_equal(image[16:25, 27:32], echo[16:25, 27:32])
        self.assertGreater(np.max(echo[12:31, 10:23]), 65)
        np.testing.assert_array_equal(trail.over(8, image), image)
        with self.assertRaises(ValueError):
            trail.expose(4, image, matte)


if __name__ == "__main__":
    unittest.main()
