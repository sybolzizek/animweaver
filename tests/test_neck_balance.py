"""Check rest-space neck length changes without a Blender runtime."""

import numpy as np
import pytest

from operators.neck_balance import support_field


PIVOTS = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
RIM = 0.35


def test_jaw_lock_limb_lock_and_continuous_join():
    points = np.array(
        [
            [0, -0.23, RIM],
            [0.43, 0.0, 0.29],
            [1.0, 0.0, 0.24],
            [1.55, 0.0, 0.0],
            [0.02, -0.43, 0.94],
            [0.0, 0.0, -1.3],
        ]
    )
    p = points.copy()
    q = support_field(p, PIVOTS, RIM)
    np.testing.assert_array_equal(p, points)
    np.testing.assert_array_equal(q[3:], p[3:])
    assert 0.10 < q[0, 2] - RIM < 0.13
    assert q[1, 2] - p[1, 2] > q[2, 2] - p[2, 2] > 0
    np.testing.assert_array_equal(support_field(p, PIVOTS, RIM, lift=0), p)
    np.testing.assert_array_equal(
        support_field(p, PIVOTS, RIM, influence=np.zeros(len(p))), p
    )
    np.testing.assert_array_equal(
        support_field(p, PIVOTS, RIM, influence=np.ones(len(p))), q
    )


def test_symmetric_scaled_translated_character():
    p = np.random.default_rng(14).uniform(-1, 1, (200, 3))
    q = support_field(p, PIVOTS, RIM)
    scale = np.array([-0.15, 0.15, 0.15])
    origin = np.array([-0.12, 1.0, 1.35])
    actual = support_field(
        p * scale + origin, PIVOTS * scale + origin, RIM * scale[2] + origin[2]
    )
    np.testing.assert_allclose(actual, q * scale + origin, atol=1e-12)


def test_vertical_sections_keep_order_at_maximum_lift():
    x, y, z = np.meshgrid(
        np.linspace(0, 1.5, 12),
        np.linspace(-0.8, 0.8, 11),
        np.linspace(-1, 1, 401),
        indexing="ij",
    )
    p = np.stack((x, y, z), -1)
    q = support_field(p.reshape(-1, 3), PIVOTS, RIM, lift=0.16).reshape(p.shape)
    assert np.diff(q[..., 2], axis=2).min() > 0.002


def test_reject_invalid_registration():
    for pivots, rim, lift in (
        (PIVOTS, RIM, 0.5),
        (PIVOTS, 2.0, 0.1),
        (PIVOTS * 0.0, RIM, 0.1),
    ):
        with pytest.raises(ValueError):
            support_field(PIVOTS, pivots, rim, lift=lift)
    with pytest.raises(ValueError):
        support_field(PIVOTS, PIVOTS, RIM, influence=[1.0])
