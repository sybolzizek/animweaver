"""Recover a smooth curved patch, then wrap a different indexed mesh onto it."""

import numpy as np
from scipy.spatial.transform import Rotation
from operators.surface_edit import (
    DepthMap,
    GraphLevel,
    match_depth_views,
    register_depths,
    reconstruct_target,
    transfer_topology,
    transfer_detail_error,
    inspect_surface,
    local_guard,
)
from operators.surface_edit.projection import project_camera
from operators.surface_edit.reconstruction import _rays


def height(x, y):
    return 0.34 * x**2 + 0.22 * y**2 - 0.12


def surface(x, y):
    return np.column_stack((x, y, height(x, y)))


def test_long_rim():
    x, y = np.mgrid[:240, :2].reshape(2, -1)
    p = np.c_[x, y, 0.0 * x]
    i = np.arange(0, len(x) - 2, 2)
    faces = np.vstack([np.c_[i, i + 1, i + 2], np.c_[i + 1, i + 2, i + 3]])
    proposal = p.copy()
    proposal[2:, 2] = 100
    q, alpha = local_guard(p, faces, p, proposal, min_normal_dot=0.8)
    assert 0 < alpha[-1] < 1 and np.all(q[:2] == p[:2])
    assert inspect_surface(p, q, faces, min_normal_dot=0.8)["within_bounds"]


def test_match():
    import cv2

    texture = np.random.default_rng(0).integers(0, 256, (192, 192), dtype=np.uint8)
    images = {0: texture, 1: cv2.resize(texture, (192, 192))}
    views = {}
    for k in images:
        angle = np.deg2rad(k * 20)
        m = np.array(
            [[np.cos(angle), 0, np.sin(angle), 96], [0, 1, 0, 96], [0, 0, 0, 1]]
        )
        views[k] = DepthMap(m, np.ones(texture.shape), np.zeros((*texture.shape, 3)))
    xy = match_depth_views(views, images)
    assert len(xy[0]) > 10 and np.allclose(xy[0], xy[1])


def test_reconstruction():
    views = {}
    tracks = {}
    x, y = np.mgrid[-0.45:0.46:0.15, -0.45:0.46:0.15].reshape(2, -1)
    truth = surface(x, y)
    uv = np.indices((81, 81))[::-1].reshape(2, -1).T
    for key, angle, slope in zip("abc", [0.0, -27.0, 35.0], [2.0, 4.0, 0.6]):
        r = Rotation.from_euler("y", angle, degrees=True).as_matrix()
        m = np.eye(3, 4)
        m[:2, :3] = 50 * r[:2]
        m[:2, 3] = 40
        m[2, :3] = r[2] * (0.15 if key == "c" else 0.0)
        m[:2, :3] += 40 * m[2, :3]
        m[2, 3] = 1.0
        o, d = _rays(m, uv)
        t = np.zeros(len(o))
        for _ in range(12):
            p = o + t[:, None] * d
            a, b, c = p.T
            t -= (c - height(a, b)) / np.maximum(
                0.1, d[:, 2] - 0.68 * a * d[:, 0] - 0.44 * b * d[:, 1]
            )
            t = np.clip(t, -2.0, 2.0)
        n = np.column_stack((0.68 * a, 0.44 * b, -np.ones(len(a)))) @ r.T
        mask = (abs(a) < 0.65) & (abs(b) < 0.65)
        mask &= (a + 0.32) ** 2 + (b - 0.31) ** 2 > 0.11**2
        depth = (p @ r[2]) / slope + 0.76
        depth[~mask] = np.nan
        tracks[key] = project_camera(truth, m)[0]
        if key == "b":
            m[1, 3] += 0.85
        views[key] = DepthMap(
            m,
            depth.reshape(81, 81),
            n.reshape(81, 81, 3),
            mask.reshape(81, 81),
            slope * 1.15,
        )
    registration = register_depths(views, tracks, tolerance=0.02, pixel_sigma=0.25)
    assert registration["report"]["b"]["median_px"] < 0.1
    assert abs(registration["report"]["b"]["scale"] - 4.0) < 0.12
    target = reconstruct_target(
        registration,
        voxel=0.019,
        truncation=0.10,
        screen=0.18,
        stride=1,
        pixel_sigma=0.25,
    )
    a, b, c = target.vertices.T
    error = abs(height(a, b) - c)
    assert np.percentile(error, 90) < 0.01
    assert ((a + 0.32) ** 2 + (b - 0.31) ** 2).min() > 0.075**2
    assert (target.support >= 2).sum() > 1000
    x, y = np.mgrid[-0.5:0.51:0.05, -0.5:0.51:0.05].reshape(2, -1)
    p = surface(x, y)
    p[:, 2] += 0.045
    i = np.arange(len(x)).reshape(21, 21)[:-1, :-1].ravel()
    f = np.vstack([np.c_[i, i + 1, i + 21], np.c_[i + 1, i + 22, i + 21]])

    def wrap(t, **options):
        return transfer_topology(
            p,
            f,
            t,
            [GraphLevel(0.13, 0.2, 0.03)],
            regions={"patch": np.ones(len(p))},
            pins=[1],
            limit=0.06,
            radius=0.13,
            **options,
        )

    out = wrap(target)
    q = out["positions"]
    assert np.array_equal(out["faces"], f) and np.array_equal(q[1], p[1])
    assert np.array_equal(q[out["support"] == 0], p[out["support"] == 0])
    assert inspect_surface(p, q, f)["within_bounds"]
    remaining = abs(q[:, 2] - height(*q[:, :2].T))
    print(
        "p90",
        np.percentile(error, 90),
        "median after",
        np.median(remaining),
        out["report"],
    )
    assert np.median(remaining) < 0.008
    jitter = p.copy()
    jitter[:, 2] += 0.01 * (-1.0) ** np.arange(len(p))
    assert transfer_detail_error(p, f, jitter, scale=0.1)["fine_rms"] > 0.008
    assert transfer_detail_error(p, f, p + 0.01, scale=0.1)["fine_rms"] < 1e-8
    guarded = wrap(target, detail_guard=(0.1, 0.00001))
    assert guarded["report"]["status"] == "detail_rejected"
    np.testing.assert_array_equal(guarded["positions"], p)
    target.support[:] = 1
    assert np.array_equal(wrap(target)["positions"], p)
    with np.testing.assert_raises(ValueError):
        register_depths(
            dict(a=views["a"], b=views["a"]),
            dict(a=tracks["a"], b=tracks["a"]),
            tolerance=0.02,
        )
    with np.testing.assert_raises(ValueError):
        reconstruct_target(
            registration, voxel=1.0e-5, truncation=0.10, screen=0.18, max_voxels=1000
        )


if __name__ == "__main__":
    test_long_rim()
    test_match()
    test_reconstruction()
