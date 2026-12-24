"""Regression checks for a fitted torso on any paired MH performance."""

from pathlib import Path
import sys
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.athlete_fit import anatomy
from operators.body_tasks import act, origins
from operators.foreshorten import _world
from operators.hand_arc import _skeleton
from operators.spinal_arc import articulate


def test_relief():
    x, z = np.meshgrid(np.linspace(-0.8, 0.8, 401), np.linspace(-0.3, 1.8, 405))
    height, lines, fascia = anatomy(x, z)
    for field in (height, lines, fascia):
        assert np.isfinite(field).all()
        assert not np.any(field[(abs(x) > 0.665) | (z < -0.09) | (z > 1.60)])
    assert height.min() < -0.004 and 0.035 < height.max() < 0.08
    assert np.abs(np.diff(height, axis=1)).max() < 0.012
    for field in (lines, fascia):
        assert 0 <= field.min() < 0.5 < field.max() <= 1
    # The two sides may have unequal intersections but must carry similar mass.
    left, right = [height[sign * x > 0].sum() for sign in (-1, 1)]
    assert abs(left / right - 1) < 0.03


def test_idle():
    clock = np.arange(10)
    track = {"time": clock}
    idle = [(0, 0, 0, 0, 0), (9, 0, 0, 1, 1)]
    weights, err = articulate(track, {}, idle)
    assert not err.any() and weights[-1, 3] == 1 and len(track) == 1
    for curve, free in (
        (idle[::-1], None),
        (idle, np.ones(9)),
        (idle, np.full(10, 1.1)),
        ([idle[0], (2, 0, 0, 0, -0.1)], None),
        ([idle[0], (1, 35, 0, 1, 0)], None),
    ):
        try:
            articulate(track, {}, curve, free=free)
        except ValueError:
            continue
        raise AssertionError("Invalid spine load accepted")


def check_take(take, path):
    rest = json.loads(path.read_text())
    bones = _skeleton(rest)
    data = dict(np.load(take))
    t = data["time"]
    a, mid, b = t[[len(t) // 4, len(t) // 2, len(t) * 3 // 4]]
    curve = [(a, 0, 0, 0, 0), (mid, 9, -4, 0.86, 0.5), (b, 0, 0, 0, 0)]
    ix = np.flatnonzero((t > a) & (t < b))
    src = _world(data, "A", bones, ix)
    base = data["A_move"][ix] * rest["scale"]
    old = origins(bones, src, base)
    for free in (0, 1):
        target = {k: v.copy() for k, v in data.items()}
        weights, error = articulate(target, rest, curve, free=np.full(len(t), free))
        assert np.isfinite(error).all() and not np.any(error[(t < a) | (t > b)])
        assert weights[len(t) // 2, 0] == 9
        for k, value in data.items():
            if k.startswith(("B", "A_thigh", "A_calf", "A_foot", "A_finger", "A_move")):
                np.testing.assert_array_equal(value, target[k])
            elif len(value.shape) and len(value) == len(t):
                mask = (t < a) | (t > b)
                np.testing.assert_array_equal(value[mask], target[k][mask])
        now = _world(target, "A", bones, ix)
        new = origins(bones, now, base)
        np.testing.assert_allclose(now["head"], src["head"], atol=1e-6)
        assert np.max(abs(now["spine01"] - src["spine01"])) > 0.09
        for j, side in enumerate((".L", ".R")):
            wrist = "wrist" + side
            spin = now[wrist] @ src[wrist].transpose(0, 2, 1)
            if free:
                assert error[:, j].max() < 1e-5
            else:
                np.testing.assert_allclose(now[wrist], src[wrist], atol=1e-6)
                dist = np.linalg.norm(new[wrist] - old[wrist], axis=1)
                np.testing.assert_allclose(dist, error[ix, j], atol=1e-6)
            for mark in ("A:tips", "A:grip"):
                key = mark + side
                if key in data:
                    expected = new[wrist] + act(spin, data[key][ix] - old[wrist])
                    np.testing.assert_allclose(target[key][ix], expected, atol=1e-6)


if __name__ == "__main__":
    test_relief()
    test_idle()
    if len(sys.argv) > 1:
        check_take(*map(Path, sys.argv[1:]))
    print("Spinal arc and fitted torso OK")
