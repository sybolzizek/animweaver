import numpy as np
from operators.relief_path import swept_profile


def test_vertical_end_and_offset():
    x, y = np.meshgrid(np.arange(-15, 16), np.arange(-40, 41))
    line = [(0, -20), (0, -20), (0, 20)]
    f = swept_profile(x, y, line, [(3, 2, 5)])
    assert abs(f[40, 12] - 5) < 0.12
    assert f[0].max() == 0 and f[-1].max() == 0
    assert np.allclose(f, swept_profile(x, y, line[::-1], [(-3, 2, 5)]))


def test_no_sign_seam():
    x, y = np.meshgrid(np.arange(-50, 51), np.arange(-50, 51))
    z = swept_profile(x, y, [(0, 0), (10, -20), (35, -25)], [(4, 14, 8)])
    assert np.isfinite(z).all() and np.max(abs(np.diff(z, axis=1))) < 1.2


def test_background_is_not_geometry():
    from operators.relief_path import registered_span

    rgb = np.full((2, 100, 3), 18.0)
    rgb[0, 15:86] = [89, 67, 32]
    bounds = [[12, 89], [16, 84]]
    for scale in (1, 255):
        assert np.allclose(registered_span(rgb / scale, bounds), [[16, 84], [16, 84]])
