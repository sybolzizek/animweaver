"""Local scale/offset, support, image alignment, and guard locality regressions."""

import numpy as np
import cv2
from scipy.sparse import eye
from operators.surface_edit import (
    DepthMap,
    calibrate_depths,
    inspect_surface,
    reconstruct_sheet,
)
from operators.surface_edit.projection import project_camera
from operators.surface_edit.reconstruction import _rays
from operators.surface_edit.sheet import _safe_update


def plane():
    y, x = np.indices((25, 25)) * 0.04 - 0.48
    p = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    a = np.arange(len(p)).reshape(x.shape)[:-1, :-1].ravel()
    f = np.vstack([np.c_[a, a + 25, a + 1], np.c_[a + 1, a + 25, a + 26]])
    return p, f


def test_local():
    p, f = plane()
    x, y, z = p.T
    pins = x < -0.45
    direction = np.full(len(p), 0.024)
    direction[x > 0.08] = 0.14 * np.sign(y[x > 0.08] + 0.015)
    direction[(x > 0.08) & (y > 0.14)] = -0.14
    direction[(x > 0.08) & (y < -0.14)] = 0.14
    trace = {}
    args = (
        p,
        f,
        np.tile([0.0, 0.0, 1.0], (len(p), 1)),
        z,
        eye(len(p), format="csc"),
        direction,
        np.flatnonzero(~pins),
        np.full(len(p), 0.2),
        0.8,
    )
    legacy = _safe_update(*args, local_steps=False)[1]
    _, q, _, _ = _safe_update(*args, trace=trace)
    assert inspect_surface(p, q, f, min_normal_dot=0.8)["within_bounds"]
    np.testing.assert_array_equal(q[pins], p[pins])
    assert trace["local_limited"] and trace["local_full"]
    assert q[300, 2] == 0.0
    assert q[304, 2] > 3 * legacy[304, 2]
    print("local", trace)


def fixture():
    views, tracks, images = {}, {}, {}
    truth = plane()[0][::7] + [0.0, 0.0, 0.031]
    texture = cv2.GaussianBlur(
        np.random.default_rng(500).integers(0, 256, (256, 256), dtype=np.uint8),
        (3, 3),
        0.9,
    )
    xy = np.indices((161, 161))[::-1].reshape(2, -1).T
    for k, theta in enumerate([0.0, 0.50, -0.48]):
        s, c = np.sin(theta), np.cos(theta)
        camera = np.array(
            [[120 * c, 0, 120 * s, 80], [0, 120.0, 0, 80], [0, 0, 0, 1.0]]
        )
        origin, rays = _rays(camera, xy)
        t = (0.031 - origin[:, 2]) / rays[:, 2]
        pts = origin + t[:, None] * rays
        x, y = pts[:, :2].T
        mask = (abs(x) < 0.61) & (abs(y) < 0.61)
        normal = np.broadcast_to([-s, 0.0, -c], (161, 161, 3)).copy()
        views[k] = DepthMap(
            camera,
            (t + 0.028 + 0.02 * x).reshape(161, 161),
            normal,
            mask.reshape(161, 161),
        )
        tracks[k] = project_camera(truth, camera)[0]
        maps = (128 + pts[:, :2] * 120).astype("f").reshape(161, 161, 2)
        images[k] = cv2.remap(texture, maps, None, cv2.INTER_LINEAR)
    return dict(views=views, tracks=tracks, points=truth), images


def test_depth():
    reg, images = fixture()
    original = reg["views"][0].depth.copy()
    reg["tracks"][0][0] += 50
    reg["tracks"][1][1] = np.nan
    reg["tracks"][2][1] = np.nan
    clean = calibrate_depths(reg, tolerance=0.06)
    assert np.isnan(clean["tracks"][0][:2]).all()
    np.testing.assert_array_equal(reg["views"][0].depth, original)
    center = np.s_[30:130, 30:130]
    corrected = clean["views"][0].depth[center]
    assert np.median(abs(corrected - 0.031)) < 0.004
    p, f = plane()
    opts = dict(
        stride=2, tolerance=0.06, limit=0.08, scales=[0.055, 0.024], iterations=2
    )
    res = reconstruct_sheet(reg, p, f, images=images, **opts)
    err = np.median(abs(res["target"].vertices[:, 2] - 0.031))
    print("patch error", err, res["fusion"])
    assert err < 0.004 and res["fusion"]["stereo_vertices"] > 400
    assert np.isfinite(res["target"].confidence).all()
    flat = {k: np.full_like(img, 100) for k, img in images.items()}
    assert (
        reconstruct_sheet(reg, p, f, images=flat, **opts)["fusion"]["stereo_vertices"]
        == 0
    )
    with np.testing.assert_raises(ValueError):
        reconstruct_sheet(reg, p, f, images={}, **opts)
    for v in reg["views"].values():
        v.confidence[:, 79:81] = False
    for xy in reg["tracks"].values():
        xy[xy[:, 0] >= 79] = np.nan
    out = calibrate_depths(reg, tolerance=0.06)
    right = reg["views"][0].confidence & (np.arange(161) >= 81)
    np.testing.assert_array_equal(out["views"][0].depth[right], original[right])


def test_fold():
    from operators.surface_edit.sheet import _filter_motion, _normals

    p, f = plane()
    x, y = p[:, :2].T
    fold = 0.036 * np.exp(-(((x + 0.05) / 0.038) ** 2))
    p[:, 2] += fold
    truth = p.copy()
    truth[:, 2] += 0.03 + 0.012 * np.cos(3 * x) * np.sin(4 * y)
    noisy = truth + np.random.default_rng(42).normal(0, 0.005, p.shape)
    q, report = _filter_motion(
        p, f, noisy, 0.062, 0.06, np.tile([0.0, 0.0, 1.0], (len(p), 1))
    )
    assert report["max_step"] <= 0.06
    np.testing.assert_array_equal(q[:, :2], p[:, :2])

    def error(v):
        dot = (_normals(truth, f) * _normals(v, f)).sum(1)
        return np.median(np.degrees(np.arccos(dot.clip(-1, 1))))

    assert error(q) < 0.35 * error(noisy)
    assert np.max(abs(q[:, 2] - truth[:, 2])) < 0.007
    print("fold normal median", error(noisy), error(q))
    reg, images = fixture()
    v, f = plane()
    out = reconstruct_sheet(
        reg,
        v,
        f,
        [0.05, 0.022],
        images=images,
        stride=2,
        limit=0.08,
        tolerance=0.06,
        motion_scale=0.04,
    )
    assert out["motion_filter"]["scale"] == 0.04
    assert np.median(abs(out["target"].vertices[:, 2] - 0.031)) < 0.004


if __name__ == "__main__":
    test_fold()
    test_local()
    test_depth()
