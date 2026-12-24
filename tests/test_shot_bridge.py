"""Cut continuity at fractional pixels, no RGB halo from transparent texels."""

import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.shot_bridge import inverse_crop, over


def test_center():
    size = np.array([640, 270])
    center = np.array([0.47, 0.55])
    offset = np.array([0.5, -0.33])
    m = inverse_crop(*size, 0.85, center, offset)
    np.testing.assert_allclose(m @ np.r_[size / 2, 1], center * size + offset)


def test_transparency():
    bg = np.full((4, 6, 3), 40, np.uint8)
    a = np.zeros((4, 6, 4), np.uint8)
    a[:, :3] = [120, 120, 120, 255]
    a[:, 3:] = [255, 0, 0, 0]
    m = inverse_crop(6, 4, 1, (0.5, 0.5), (0.5, 0))
    out = over(bg, a, m)
    np.testing.assert_allclose(out[:, 2], 80)
    np.testing.assert_allclose(out[:, 3:], 40)


if __name__ == "__main__":
    test_center()
    test_transparency()
    print("PASS")
