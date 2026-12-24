"""The active neck remains registered to its shoulders through a socket swap."""

import numpy as np
import pytest
from operators.cervical_fit import Girdle, anatomy


SHOULDERS = np.array([[-1, 0, -0.13], [1, 0, -0.13]])
COLLAR = np.array([[-0.11, 0, 0], [0.11, 0, 0]])


def test_cervical_field_is_paired_and_fits_texture_range():
    x, h = np.meshgrid(np.linspace(-1, 1, 413), np.linspace(-0.68, 1.86, 419))
    height, crease, sheen = anatomy(x, h)
    assert -0.08 < height.min() < -0.011 < 0 < 0.032 < height.max() < 0.08
    assert np.max(abs(np.diff(height, axis=1))) < 0.005
    assert np.max(abs(np.diff(height, axis=0))) < 0.005
    for channel in (height, crease, sheen):
        np.testing.assert_allclose(channel, channel[:, ::-1], atol=1e-12)
        assert not channel[(abs(x) > 0.98) | (h > 1.75) | (h < -0.57)].any()
    for channel in crease, sheen:
        assert 0 <= channel.min() < 0.25 < channel.max() <= 1


def test_support_stops_at_splice_and_jaw_keeps_anterior_silhouette():
    field = Girdle(SHOULDERS, COLLAR, 0.51)
    p = np.array(
        [
            [0.46, 0.10, 0.17],
            [0.14, -0.38, 0.22],
            [0.25, -0.25, 0.51],
            [0.18, -0.73, 0.63],
            [0, -0.89, 0.78],
            [0.10, 0.03, 1.07],
            [0, -0.08, -1.30],
        ]
    )
    supported = field.support(p, 0.06)
    np.testing.assert_array_equal(supported[2:], p[2:])
    assert supported[0, 2] > p[0, 2] + 0.065
    gate = field.chart(p)[:, 2]
    assert gate[1] > 0.95 and gate[2] > 0.9
    assert not gate[3:].any()
    q = field.contraction(p, 1)
    assert q[1, 1] < -0.01 and q[0, 2] > 0.01
    np.testing.assert_array_equal(q[2:], np.zeros_like(q[2:]))
    with pytest.raises(ValueError):
        Girdle(SHOULDERS, COLLAR, -0.02)


def test_support_scales_and_contraction_changes_sides_with_body():
    p = np.random.default_rng(8).uniform(-0.56, 0.56, (502, 3))
    a = Girdle(SHOULDERS, COLLAR, 0.51)
    scale = np.array([-0.175, 0.175, 0.175])
    origin = np.array([-0.023, 0.214, 1.16])
    b = Girdle(
        SHOULDERS * scale + origin, COLLAR * scale + origin, 0.51 * scale[2] + origin[2]
    )
    np.testing.assert_allclose(
        b.support(p * scale + origin, 0.06), a.support(p, 0.06) * scale + origin
    )
    np.testing.assert_allclose(
        b.contraction(p * scale + origin, -1), a.contraction(p, 1) * scale, atol=1.0e-13
    )
