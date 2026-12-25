"""Cadence reports for cut boundaries, held poses and slow changes."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np

from operators.pose_compare import cadence


@unittest.skipUnless(find_spec("cv2"), "OpenCV required for video review")
class CadenceTest(unittest.TestCase):
    def review(self, levels, count=None, **options):
        info = dict(rate=24, count=count or len(levels), width=32, height=16)
        with (
            patch("operators.pose_compare.probe", return_value=info),
            patch("cv2.VideoCapture") as capture,
        ):
            clip = capture.return_value
            clip.read.side_effect = [
                (True, np.full((16, 32, 3), level, dtype=np.uint8)) for level in levels
            ] + [(False, None)]
            clip.grab.return_value = len(levels) > info["count"]
            try:
                return cadence("take.mp4", **options)
            finally:
                if capture.called:
                    clip.release.assert_called_once()

    def test_identical_frames_across_cut_do_not_merge(self):
        report = self.review([10, 20, 20, 20, 20, 20, 30], cuts=np.array([3]))
        self.assertEqual(report["pair_count"], 5)
        self.assertEqual(report["near_ratio"], 3 / 5)
        self.assertEqual(report["run_lengths"], {1: 2, 2: 1, 3: 1})
        self.assertEqual(report["shots"][0]["near_pairs"], 1)
        self.assertEqual(
            report["longest_hold"], dict(start=3, stop=6, frames=3, seconds=0.125)
        )

    def test_each_frame_is_a_shot(self):
        report = self.review([20, 20], cuts=[1])
        self.assertEqual(report["run_lengths"], {1: 2})
        self.assertIsNone(report["near_ratio"])
        self.assertIsNone(report["longest_hold"])

    def test_gradual_drift_does_not_create_a_false_long_freeze(self):
        report = self.review(range(10), threshold=2)
        self.assertEqual(report["near_pairs"], 9)
        self.assertEqual(report["run_lengths"], {2: 5})
        self.assertEqual(report["longest_hold"]["stop"], 2)

    def test_unbroken_hold_is_reported_without_failure(self):
        report = self.review([80] * 48)
        self.assertEqual(report["longest_hold"]["seconds"], 2)
        self.assertEqual(report["run_lengths"], {48: 1})

    def test_invalid_clock_and_decode_errors(self):
        for cuts in ([0], [2], [1, 1], [0.5]):
            with self.assertRaises(ValueError):
                self.review([0, 1], cuts=cuts)
        for count in (1, 3):
            with self.assertRaises(ValueError):
                self.review([0, 1], count=count)
        with self.assertRaises(ValueError):
            self.review([0], threshold=float("nan"))
