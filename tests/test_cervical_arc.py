"""Frame invariants for the joined neck and its local Cycles pass."""

import numpy as np
import pytest

from operators.cervical_arc import Sections, subauricular
from operators.local_exposure import combine, window


def series():
    a = np.arange(48) * (np.pi / 24)
    ring = np.c_[0.5 * np.cos(a), 0.4 * np.sin(a), np.zeros_like(a)]
    h = np.linspace(-0.2, 0.74, 39)
    rest = np.vstack([ring + [0, 0, z] for z in h])
    weight = np.full(len(rest), 0.76)
    weight[::48] = 0
    pose = rest.copy()
    pose[:, 0] += 0.17 * np.exp(-(((pose[:, 2] - 0.27) / 0.18) ** 2))
    return Sections(rest, weight, ring), pose


def test_neck_does_not_move_jaw_and_reduces_lateral_drift():
    fit, pose = series()
    delta = fit.delta(pose)
    np.testing.assert_array_equal(delta[::48], 0)
    np.testing.assert_array_equal(delta[pose[:, 2] > 0.68], 0)
    bend = abs(pose[:, 2] - 0.27) < 0.02
    assert (pose + delta)[bend, 0].mean() < pose[bend, 0].mean() * 0.5
    with pytest.raises(ValueError):
        fit.delta(pose[:-1])


def test_section_solve_is_view_independent():
    fit, pose = series()
    rot = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]], float)
    expected = fit.delta(pose) @ rot
    actual = fit.delta(pose @ rot + [42, 12, -6])
    np.testing.assert_allclose(actual, expected, atol=1.0e-11)


def test_under_ear_correction_has_bounded_support():
    p = np.array(
        [
            [0.5, 0, 0.08],
            [-0.5, 0, 0.08],
            [0.43, -0.25, 0.04],
            [0.35, 0.1, -0.4],
            [0.5, 0, 0.4],
            [0.72, 0, 0.15],
        ]
    )
    q = subauricular(p, np.zeros(3), 1)
    assert q[0, 0] == -q[1, 0] and 0.4 < q[0, 0] < 0.5
    np.testing.assert_array_equal(p[2:], q[2:])
    np.testing.assert_array_equal(p[:, 2], q[:, 2])


def test_render_border_keeps_native_pixels():
    clip = np.array([[-0.3, 0.4, 0.5, 1.0], [0.45, -0.2, 0.5, 1.0]])
    bounds = window(clip, 720, 304)
    a = np.full((304, 720, 3), 25, np.uint8)
    b = np.full_like(a, 27)
    b[130:160, 310:430] = 120
    im, err = combine(a, b, bounds)
    np.testing.assert_array_equal(im[:, 0], a[:, 0])
    np.testing.assert_array_equal(im[130:160, 310:430], b[130:160, 310:430])
    assert err == 2.0
    clip[0, -1] = -1
    full = window(clip, 720, 304)
    assert full == [0, 0, 720, 304]
    np.testing.assert_array_equal(combine(a, b, full)[0], b)
