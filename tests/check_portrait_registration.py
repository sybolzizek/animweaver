"""A foreground collar must not displace the side camera, even when mirrored."""

from types import SimpleNamespace
import numpy as np
from operators.portrait_run.profile_rays import calibrate_profile
from operators.portrait_run.bake import occlusion_support


def test_isolated_clothing():
    rgb = np.full((280, 240, 3), 95, "uint8")
    rows = np.arange(280)
    start = 100 - np.rint(25 * np.exp(-(((rows - 139) / 18) ** 2))).astype(int)
    skin = (np.arange(240)[None, :] >= start[:, None]) & (rows[:, None] < 226)
    rgb[skin] = (201, 124, 105)
    rgb[198:207, 14:] = 157
    landmarks = np.zeros((478, 2))
    landmarks[1] = [75, 139]
    landmarks[152] = [100, 221]
    landmarks[[468, 473], 1] = 92
    for mirror in (False, True):
        order = -1 if mirror else 1
        pts = landmarks.copy()
        if mirror:
            pts[:, 0] = 239 - pts[:, 0]
        profile = SimpleNamespace(y=np.arange(-81.0, 69.0, 1.5))
        info = calibrate_profile(
            profile, rgb[:, ::order], pts, skin[:, ::order].astype(float)
        )
        assert info["origin_px"] == 75 and info["previous_outer_px"] == 14
        assert 70 < info["kept"] < 100
        assert profile.depth.max() <= 75
        assert not np.any((profile.y > -73) & (profile.y < -68))


def test_veil():
    prob = np.zeros((20, 70, 19), "f")
    assert np.all(occlusion_support(prob, 180) == 1)
    prob[:, :20, 13] = 1
    prob[7, 21, 6] = 1
    a = occlusion_support(prob, 180)
    assert np.all(a[:, :20] == 0) and np.all(a[:, 58:] == 1)
    assert a[7, 21] == 1 and a[4, 21] == 0
    assert np.all(np.diff(a[4]) >= 0)


if __name__ == "__main__":
    test_isolated_clothing()
    test_veil()
    print("Profile and occlusion regressions passed")
