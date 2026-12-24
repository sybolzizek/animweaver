"""Regression for the two-actor take. Run in the numerical environment.
Pass an exported rest JSON to exercise the complete skeleton as well.
"""

from pathlib import Path
import sys
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.impact_finish import smoke_plate, soft_holdout, strike
from operators.partner_motion import Partner, solve_pair
from operators.portrait_run.action_track import Intervals


def test_expressions():
    curve = Intervals([(2, 0, 0.8), (4, 0.7, 0.2), (9, 0.7, 0.2), (11, 0.2, 0.7)])
    y = np.array([curve(t) for t in np.arange(0, 13, 0.125)])
    np.testing.assert_allclose(y[:16], np.tile([0, 0.8], (16, 1)))
    np.testing.assert_allclose(y[32:72], np.tile([0.7, 0.2], (40, 1)))
    np.testing.assert_allclose(y[-1], [0.2, 0.7])
    assert np.all((y >= -1e-7) & (y <= 0.800001))
    try:
        Intervals([(2, 0), (2, 1)])
    except ValueError:
        pass
    else:
        raise AssertionError("Conflicting duplicate times")


def test_pass():
    m = np.zeros((72, 128), np.uint8)
    m[8:64:2, 30:98:2] = 255
    foreground = soft_holdout(m)
    assert foreground[36, 64] > 0.99 and foreground[0, 0] < 0.01
    frame = np.full((216, 384, 3), 148, "uint8")
    fog = smoke_plate(frame, m, 0.5, seed=17)
    np.testing.assert_array_equal(fog[108, 192], frame[108, 192])
    np.testing.assert_array_equal(fog, smoke_plate(frame, m, 0.5, seed=17))
    assert np.abs(fog[0, 0].astype(float) - frame[0, 0]).mean() > 25
    np.testing.assert_array_equal(frame, smoke_plate(frame, m, 0.5, density=0.0))
    for x, y in [(0, 0), (0.5, 0.5), (1, 1)]:
        out = strike(frame.astype("f"), 0.01, x, y, strength=1, seed=7)
        assert out.shape == frame.shape and np.isfinite(out).all()
        assert np.sum(out) > np.sum(frame)


def check_rig(rest):
    a, b = Partner(rest, 1), Partner(rest, -1, scale=1.11)
    for p, facing in [(a, 1), (b, -1)]:
        for t, goal in [
            (0, "guard jaw"),
            (6, "=R rib" if p is a else "jaw =L"),
            (12, "pull @chest" if p is a else "guard jaw"),
            (18, "guard jaw"),
        ]:
            p.beat(t, -0.39 * facing, goal, load=0.17)
        p.base()
    t = np.arange(19, dtype=float)
    data = solve_pair(
        rest, (a.setup(), b.setup()), t, sweeps=[("A", "L", "R", 9, 12, 15)]
    )
    for name, arr in data.items():
        assert len(arr) == len(t) and np.isfinite(arr).all(), name
        if name.endswith(":matrix"):
            np.testing.assert_allclose(np.linalg.det(arr), 1, rtol=1e-5)
    for actor in "AB":
        for side in "LR":
            for start, end in [
                ("knee", "foot"),
                ("shoulder", "elbow"),
                ("elbow", "wrist"),
            ]:
                d = np.linalg.norm(
                    data[f"{actor}:{start}.{side}"] - data[f"{actor}:{end}.{side}"],
                    axis=-1,
                )
                assert np.ptp(d) < 1e-5, (actor, side, start, end, d.min(), d.max())


if __name__ == "__main__":
    test_expressions()
    test_pass()
    if len(sys.argv) > 1:
        check_rig(json.loads(Path(sys.argv[1]).read_text()))
    print("OK")
