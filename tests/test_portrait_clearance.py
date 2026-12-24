"""Aperture-preserving local corrections for rigid secondary portrait meshes."""

import numpy as np
import pytest
from operators.portrait_clearance import seat_optic, seat_cavity


def dome():
    theta, radius = np.meshgrid(np.arange(16) * np.pi / 8, np.arange(1, 11) * 0.1)
    x = (np.cos(theta) * radius).ravel()
    y = (np.sin(theta) * radius).ravel()
    return np.r_[np.c_[x, y, 0.3 * (1 - x * x - y * y)], [[0.0, 0.0, 0.3]]]


def test_optic_center_keeps_curvature_and_highlights():
    p = dome()
    q = seat_optic(p)
    r = np.linalg.norm(p[:, :2], axis=1)
    np.testing.assert_allclose(q[r < 0.46], p[r < 0.46])
    np.testing.assert_allclose(q[r > 0.96, 2], p[r > 0.96, 2] - 0.085)
    np.testing.assert_allclose(q[:, :2], p[:, :2], atol=1e-14)


def test_optic_is_stable_across_eye_rotation_scale_and_facing():
    p = dome()
    mat = np.array([[0.8, 0.6, 0], [0.0, 0.0, 1.0], [0.6, -0.8, 0.0]])
    for frame in (mat, -mat):
        np.testing.assert_allclose(
            seat_optic(p @ frame * 0.7 + 4),
            seat_optic(p) @ frame * 0.7 + 4,
            atol=1e-13,
        )


def test_cavity_opens_in_the_middle_and_seats_outside():
    p = np.r_[np.eye(3), -np.eye(3), np.eye(3) * 0.15] + 1
    q = seat_cavity(p)
    np.testing.assert_allclose(q[:6], 1 + (p[:6] - 1) * 0.895)
    np.testing.assert_allclose(q[6:], p[6:])


@pytest.mark.parametrize(
    "points", [np.zeros((6, 3)), np.eye(3), np.full((4, 3), np.nan), np.ones(5)]
)
def test_liner_rejects_invalid_points(points):
    for seat in [seat_cavity, seat_optic]:
        with pytest.raises(ValueError):
            seat(points)


def test_optic_rejects_a_ring_with_undetermined_facing():
    with pytest.raises(ValueError):
        seat_optic(dome()[64:-1])
