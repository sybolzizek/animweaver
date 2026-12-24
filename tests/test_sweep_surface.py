"""Source clock, skin/surface responsibility and image-space contact regressions."""

import numpy as np
import pytest
from operators.floor_rotation import phase_at, layer
from operators.strike_surface import distribute
from operators.action_trail import trace


def test_winding():
    events = [(10, "R"), (18, "L"), (30, "L"), (43, "R")]
    f = np.arange(51)
    p = phase_at(f, events, 1)
    assert np.all(np.diff(p) >= 0)
    np.testing.assert_allclose(p[[10, 18, 30, 43]] / np.pi, [1, 2, 4, 5])
    np.testing.assert_allclose(phase_at(f, events, 1, step=-1), -p)


def test_anchors_and_timing():
    for events in ([], [(1, "L")], [(3, "L"), (3, "R")], [(3, "bad")]):
        with pytest.raises(ValueError):
            phase_at(np.arange(8), events, 2)
    with pytest.raises(ValueError, match="shared samples"):
        layer(
            {"time": np.arange(0, 12, 2)},
            {},
            [(5, "L", "B:hip"), (8, "R", "B:hip")],
            enter=1,
            support=3,
        )


def test_passive_and_marked_contact():
    d = np.full((27, 2), 0.6)
    lock = np.zeros_like(d, bool)
    d[8:11, 0] = [-0.18, -0.22, -0.12]
    d[17:19, 1] = [-0.25, -0.27]
    d[21, :] = [-0.06, -0.11]
    d[25, 0] = 0.02
    lock[9, 0] = lock[18, 1] = lock[25, 0] = True
    root, local = distribute(d, lock, cushion=0.002)
    after = d - root[:, None] - local
    np.testing.assert_allclose(after[lock], 0.002, atol=1.0e-7)
    assert after.min() > 0.001999 and root.min() < -0.08
    np.testing.assert_array_equal(root[:2], 0.0)
    np.testing.assert_array_equal(local[:2], 0.0)
    assert np.max(abs(np.diff(root, 2))) < 0.04
    with pytest.raises(ValueError):
        distribute(d[8:], lock[8:])
    with pytest.raises(ValueError):
        distribute(d[:, 0:0], lock[:, 0:0])


def test_idle_shoes_stay_put():
    d = np.full((8, 2), 0.03)
    root, local = distribute(d, d < 0)
    np.testing.assert_array_equal(root, 0)
    np.testing.assert_array_equal(local, 0)


def test_stationary_sweep_and_release():
    img = np.full((90, 160, 3), 74, np.uint8)
    np.testing.assert_array_equal(trace(img, [[0.2, 0.5], [0.2, 0.5]]), img)
    args = dict(
        samples=[[0.25, 0.2], [0.35, 0.31], [0.59, 0.51]],
        phase=np.float64(0.32),
        front=True,
    )
    first = trace(img, **args)
    np.testing.assert_array_equal(first, trace(img, **args))
    assert first.max() > 140 and np.isfinite(first).all() and first[0, 0, 0] < 80
    np.testing.assert_array_equal(img, 74)
    with pytest.raises(ValueError):
        trace(img, [[np.nan, 0.4], [0.2, 0.5]])
