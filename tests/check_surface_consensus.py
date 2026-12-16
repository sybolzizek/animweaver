"""Controls for calibrated cameras, competing depths and coupled XYZ updates."""

import numpy as np
from scipy import sparse
from operators.surface_edit import (
    register_depths,
    reconstruct_sheet,
    Outline,
    inspect_surface,
)
from operators.surface_edit.sheet import _safe_update
from operators.surface_edit.depth_fusion import _consensus
from check_depth_fusion import fixture, plane


def test_lock():
    reg, _ = fixture()
    xyz = reg["tracks"]
    xyz[1] = xyz[1] + [1.1, 1.8]
    views = reg["views"]
    for v in views.values():
        v.scale = 1.0
    locked = register_depths(views, xyz, tolerance=0.06, fixed_cameras=True)
    free = register_depths(views, xyz, tolerance=0.06, pose_sigma=1e-9)
    for k in views:
        np.testing.assert_array_equal(locked["views"][k].camera, views[k].camera)
    assert np.linalg.norm(free["views"][1].camera - views[1].camera) > 0.1


def test_votes():
    def pair(a, b, d, w):
        return a, b, np.array([d, 0.0]), np.array([w, 0.0])

    # One bad camera involved in six similar matches, two corroborating independent pairs.
    bad = [pair(0, i, -0.05, 0.85) for i in range(1, 7)]
    rows = bad + [pair(7, 8, 0.03, 0.77), pair(9, 10, 0.031, 0.73)]
    expected = _consensus(rows, range(11), 0.01)
    d, c, m = expected
    assert 0.03 < d[0] < 0.031 and c[0] > 0.1 and not m[0].any() and m[9][0]
    assert c[1] == d[1] == 0
    rev = _consensus(rows[::-1], range(11), 0.01)
    np.testing.assert_allclose(rev[:2], expected[:2])
    d, c, m = _consensus(
        [pair(0, 1, -0.04, 0.9), pair(2, 3, 0.03, 0.9)], range(4), 0.01
    )
    assert not d.any() and not c.any() and not any(v.any() for v in m.values())
    d, c, m = _consensus([pair(0, 1, 0.02, 0.7)] * 12, range(2), 0.01)
    np.testing.assert_allclose(c, [0.7, 0.0])


def test_xyz():
    p, f = plane()
    reg, gray = fixture()
    opts = dict(stride=2, limit=0.08, tolerance=0.06, iterations=2)
    m = reg["views"][0].camera
    rows = np.arange(35, 125, 4)
    edge = Outline(
        m, np.c_[np.full(len(rows), 141.0), rows], np.tile([1.0, 0.0], (len(rows), 1))
    )
    modes = dict(images=gray, consensus=True, vector_motion=True, adaptive_detail=True)
    res = reconstruct_sheet(reg, p, f, [0.055, 0.024], outlines=[edge], **opts, **modes)
    q = res["target"].vertices
    assert np.median(abs(q[:, 2] - 0.031)) < 0.004
    assert (
        np.median(q[p[:, 0] > 0.47, 0] - 0.48) > 0.015
        and res["tangential_peak"] > 0.015
    )
    assert inspect_surface(p, q, f, min_normal_dot=0.15)["within_bounds"]
    assert np.all((res["detail_trust"] >= 0) & (res["detail_trust"] <= 1))
    dark = {k: np.zeros_like(v) for k, v in gray.items()}
    blank = reconstruct_sheet(
        reg, p, f, [0.055, 0.024], **opts, **dict(modes, images=dark)
    )
    assert not blank["detail_trust"].any()
    with np.testing.assert_raises(ValueError):
        reconstruct_sheet(reg, p, f, [0.05], axes=np.ones_like(p), **opts, **modes)
    for key in ["adaptive_detail", "consensus"]:
        with np.testing.assert_raises(ValueError):
            reconstruct_sheet(reg, p, f, [0.05], **opts, **{key: True})


def test_bound():
    p, f = plane()
    movable = np.arange(25, len(p))
    _, q, _, _ = _safe_update(
        p,
        f,
        None,
        np.zeros(p.size),
        sparse.eye(p.size, format="csc"),
        np.ones(p.size),
        movable,
        np.full(len(p), 0.015),
        0.8,
    )
    np.testing.assert_array_equal(q[:25], p[:25])
    np.testing.assert_allclose(
        np.linalg.norm(q[movable] - p[movable], axis=1), 0.015 * 0.78
    )


def test_profile():
    from operators.surface_edit.ablation import profile_error

    p, f = plane()
    cam = fixture()[0]["views"][0].camera
    rows = [0.0, 45.0, 68.0, 90.0, 120.0]
    for side, sign in [("left", -1.0), ("right", 1.0)]:
        result = profile_error((p, f), (p + [0.025, 0.0, 0.0], f), cam, rows, side=side)
        assert result["missing_reference"] == result["missing_candidate"] == 1
        assert np.isnan(result["signed_px"][0])
        np.testing.assert_allclose(result["signed_px"][1:], 3 * sign)
        np.testing.assert_allclose(result["absolute_px"], 3)
    with np.testing.assert_raises(ValueError):
        profile_error((p, f), (p, f), cam, [0.0, 1.0], side="right")


if __name__ == "__main__":
    test_profile()
    test_lock()
    test_votes()
    test_bound()
    test_xyz()
    print("camera lock, view consensus, coupled deformation and bounds OK")
