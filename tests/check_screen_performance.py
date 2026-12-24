"""Perspective framing and reach checks for a single free foreground hand."""

import sys
from pathlib import Path
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.screen_performance import rays, fit_insert, lead_hand
from operators.impact_lens import Shot


def check():
    n = 4
    rows = np.tile([1, 0, -2, 0, 0, 0, 0, 36, 0.0], (n, 1))
    origin, axis = rays(rows, [[0.5, 0.5], [0.55, 0.5], [0.5, 0.45], [0.9, 0.5]])
    np.testing.assert_allclose(axis[0], [0, 1, 0], atol=1e-6)
    np.testing.assert_allclose(origin[0], [0, -2, 0])
    assert axis[1, 0] > 0 and axis[2, 2] > 0
    tracks = {
        "time": np.arange(1, n + 1),
        "A:shoulder.L": np.zeros((n, 3)),
        "A:elbow.L": np.tile([0.24, 0, -0.1], (n, 1)),
        "A:wrist.L": np.tile([0.48, 0, 0], (n, 1)),
        "A:hand.L": np.tile([0.55, 0, 0], (n, 1)),
        "A_upperarm01.L": np.tile([1.0, 0, 0, 0], (n, 1)),
    }
    rest = {"bones": {"upperarm01.L": [None]}}
    result = lead_hand(
        tracks,
        rest,
        rows,
        [(1, 0.5, 0.5, 1), (2, 0.55, 0.5, 1), (3, 0.5, 0.45, 1), (4, 0.9, 0.5, 1)],
    )
    np.testing.assert_allclose(result[:3], 0, atol=1e-7)
    assert result[-1] > 0
    np.testing.assert_allclose(np.linalg.norm(tracks["A:hand.L"], axis=1), 0.55)
    np.testing.assert_allclose(
        np.linalg.norm(tracks["A:wrist.L"] - tracks["A:elbow.L"], axis=1), 0.26
    )
    marks = [{"A:shoulder.L": (0.5, 0.5, 1), "A:hand.L": (0.55, 0.5, 1)}]
    fitted = fit_insert(
        tracks, Shot("test", "A:shoulder.L", ((2, 0, 0, 0, 1, 36, 0.5, 0.5),)), marks
    )
    json.dumps(fitted.keys, allow_nan=False)
    print("OK")


if __name__ == "__main__":
    check()
