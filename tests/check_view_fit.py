"""Recover a rolled, off-axis perspective shot without touching the cast."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.impact_lens import Shot, _axes, _project
from operators.screen_performance import fit_view


def check():
    ticks = np.array([15, 17, 19])
    rng = np.random.default_rng(17)
    t = {str(i): rng.uniform(-0.32, 0.32, (3, 3)) for i in range(18)}
    t["time"] = ticks
    frozen = {k: v.copy() for k, v in t.items()}
    shot = Shot("insert", "0", ((15, 165, 0, -5, 0.88, 32, 0.5, 0.5),))

    def project(key):
        _, a, e, r, h, mm, gx, gy = key
        return np.array(
            [
                _project(
                    _axes(a, e, r),
                    t[str(k)][1] - t["0"][1],
                    np.array([gx, gy]),
                    h,
                    h * mm / 24,
                    16 / 9,
                )
                for k in range(18)
            ]
        )

    truth = project([17, 191, 9, 27, 0.81, 51, 0.67, 0.29])
    marks = {str(i): (*p, 25.0) for i, p in enumerate(truth)}
    spans = [("0", "1", *(truth[1] - truth[0]), 40)]
    key = fit_view(t, shot, 17, marks, vectors=spans)
    assert np.linalg.norm(project(key) - truth) < 0.03
    assert abs(key[3] - 27) < 1.5 and key[5] > 45
    for k, v in frozen.items():
        np.testing.assert_array_equal(v, t[k])
    for f, bad in [
        (18, marks),
        (17, dict(list(marks.items())[:2])),
        (17, marks | {"0": (0.7, 0.5, -1)}),
    ]:
        try:
            fit_view(t, shot, f, bad)
        except ValueError:
            continue
        raise AssertionError("Expected invalid marks or frame to fail")
    print("Perspective, roll, frame, confidence and pose isolation verified.")


if __name__ == "__main__":
    check()
