"""Optical constraints, pose holdouts and tip dynamics on small neutral fixtures."""

from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.baked_eyeline import orbit_fit, transfer_closure
from operators.shot_bridge import solve_flyby
from operators.moving_panels import inertial_offsets
from operators.exposure_trail import ShutterBank, protect_specular, short_shutter


def test_two_depth_gate_keeps_horizontal_order():
    eye = np.array([0.0, 0.4, 1.4])
    origin = np.array([0.0, -1.7, 1.07])
    aspect = 1440 / 608
    for x in np.linspace(0.33, -0.43, 20):
        bullet = np.array([0.052, -0.46, 1.68])
        p, d, error = solve_flyby(eye, bullet, origin, 0.94, (x, -0.34), aspect)
        forward = (eye - p) / d
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        delta = bullet - p
        xy = (
            np.array([right @ delta, aspect * (delta @ down)])
            * d
            / (0.94 * (forward @ delta))
        )
        np.testing.assert_allclose(xy, [x, -0.34], atol=2.0e-5)
        np.testing.assert_allclose(xy, error, atol=1.0e-6)
    with pytest.raises(ValueError):
        solve_flyby(eye, bullet, eye, 1, (0, 0), aspect)


def test_iris_axis_and_spherical_rotation():
    a, b = np.meshgrid(np.linspace(-0.46, 0.46, 61), np.linspace(-0.46, 0.46, 61))
    uv = np.c_[a.ravel(), b.ravel()]
    x, y = uv.T
    points = np.c_[x, -np.sqrt(1.0 - x * x - y * y), y]
    q = 0.29
    R = np.array([[np.cos(q), -np.sin(q), 0], [np.sin(q), np.cos(q), 0], [0, 0, 1]])
    center = [0.032, -0.12, 1.45]
    p, v = orbit_fit((points @ R.T) * 0.013 + center, 0.5 + uv)
    np.testing.assert_allclose(p, center, atol=1.0e-7)
    np.testing.assert_allclose(v, R @ [0.0, -1.0, 0.0], atol=1.0e-5)
    with pytest.raises(ValueError):
        orbit_fit(np.zeros_like(points), 0.5 + uv)


def test_closure_has_no_globe_or_remote_displacement():
    rng = np.random.default_rng(147)
    c = np.array([[0.034, -0.085, 1.5], [-0.034, -0.085, 1.5]])
    s = np.vstack([x + rng.uniform(-0.01, 0.01, (116, 3)) for x in c])
    dst = np.vstack((s, c, [0.0, -0.12, 1.388]))
    fields = [np.tile([0, 0, -0.002], (len(s), 1))] * 2
    result, d = transfer_closure(s, dst, fields, c, c, [232, 233])
    assert d < 1.0e-6 and not np.any(result[:, -3:])
    assert not result[0, 116:].any() and not result[1, :116].any()
    assert result[0, 3, 2] < -0.00195


def test_motion_lag_returns_to_zero():
    x = np.r_[np.zeros(8), np.linspace(0, 1, 9), np.ones(90)]
    y = np.c_[x, x * 0, x * 0]
    q = inertial_offsets(y, limit=0.05)
    assert abs(q).max() <= 0.05 and np.min(q[:, 0]) < -0.025
    assert q[-1, 0] == pytest.approx(0.0, abs=1.0e-6)
    assert not np.any(q[:6]) and not np.any(q[:, 1:])
    np.testing.assert_allclose(inertial_offsets(y + 2, limit=0.05), q, atol=1.0e-7)
    with pytest.raises(ValueError):
        inertial_offsets(y, frequency=0.0)


def test_trail_occlusion_and_stationary_take():
    pytest.importorskip("cv2")
    base = np.full((108, 180, 3), 36, "uint8")
    shutter = ShutterBank([[200, 229, 80], [241, 98, 71]], 25)
    for f in range(3):
        i = base.copy()
        m = np.zeros(i.shape[:2], "uint8")
        m[10:88, 35 + 44 * f : 55 + 44 * f] = 255
        i[m > 0] = [160, 158, 175]
        shutter.add(f, i, m, (45 + 44 * f, 34))
        out = shutter.composite(f, i, gain=0.81, reflection=0.43)
        if f == 0:
            np.testing.assert_allclose(i, out)
        assert np.isfinite(out).all()
    np.testing.assert_allclose(out[22:69, 129:137], i[22:69, 129:137])
    assert out[40, 49].mean() > 54
    np.testing.assert_allclose(shutter.composite(f, i, gain=0.0), i)
    with pytest.raises(ValueError):
        shutter.add(f, i, m, (0, 0))
    np.testing.assert_array_equal(short_shutter(base, base, base), base)
    lit = base.copy()
    lit[2:30, 3:48] = 255
    corrected = protect_specular(lit, base)
    assert corrected[12, 11].mean() < 80
    np.testing.assert_array_equal(corrected[55:], lit[55:])
