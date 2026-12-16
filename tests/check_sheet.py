"""Blind arc, curved shell, mismatched priors and a separate carrier topology."""

import numpy as np
from operators.surface_edit import (
    DepthMap,
    Outline,
    inspect_surface,
    reconstruct_sheet,
    transfer_multiscale,
    transfer_detail_error,
    register_depths,
)
from operators.surface_edit.projection import project_camera
from operators.surface_edit.graph_fit import section_matches
from operators.surface_edit.graph import _graph


def arc(n, h, radius):
    a, z = np.meshgrid(np.linspace(-1.79, 1.79, n), np.linspace(-0.5, 0.5, h))
    a, z = a.ravel(), z.ravel()
    v = np.c_[radius * np.sin(a), -radius * np.cos(a), z]
    i = np.arange(len(a)).reshape(h, n)[:-1, :-1].ravel()
    return v, np.vstack((np.c_[i, i + 1, i + n], np.c_[i + 1, i + 1 + n, i + n]))


def error(p, f, boundary):
    edges = _graph(p, f)[2]
    ix, pair, bary = section_matches(
        p, edges, boundary.camera, boundary.pixels, boundary.directions
    )
    xy = project_camera((p[pair] * bary[:, :, None]).sum(1), boundary.camera)[0]
    return np.mean(abs(xy[:, 0] - boundary.pixels[ix, 0]))


def test_rim():
    from scipy.sparse import eye
    from operators.surface_edit.sheet import _safe_update

    p, f = arc(21, 10, 0.6)
    ids = np.arange(len(p) + 3)
    # Near-collinear triangle, orders of magnitude smaller than the update.
    p = np.vstack((p, [[0, 0, 0], [0.002, 0, 0], [0.001, 0.00002, 0]]))
    f = np.vstack((f, ids[-3:]))
    axis = np.tile([0.0, 0.0, 1.0], (len(p), 1))
    b = np.full(len(p), 0.03)
    b[-1] = 0.08
    _, q, isolated, power = _safe_update(
        p,
        f,
        axis,
        np.zeros(len(p)),
        eye(len(p), format="csc"),
        b,
        ids,
        np.ones(len(p)),
        0.8,
    )
    assert isolated == 3 and power == 0
    assert inspect_surface(p, q, f, min_normal_dot=0.8)["within_bounds"]
    np.testing.assert_array_equal(p[-3:], q[-3:])
    np.testing.assert_allclose(q[:-3, 2] - p[:-3, 2], 0.78 * 0.03)


def test_sheet():
    radius = 0.6
    y, x = (np.indices((145, 145)) - 72) / 100
    views = {}
    tracks = {}
    truth = arc(25, 5, radius)[0].reshape(5, 25, 3)[1:-1, 9:16].reshape(-1, 3)
    noise = np.random.default_rng(12)
    for i, angle in enumerate([0, 0.44, 0.83]):
        c, s = np.cos(angle), np.sin(angle)
        m = np.array([[100 * c, 100 * s, 0, 72], [0, 0, -100, 72], [0, 0, 0, 1.0]])
        z = -np.sqrt(np.maximum(0, radius**2 - x * x))
        depth = z + 0.012 * np.sin(31 * x + i) + noise.normal(0, 0.005, x.shape)
        v = DepthMap(
            m, depth, np.stack([x, x * 0, z], axis=2) / radius, abs(x) < 0.58, 1.0
        )
        views[i] = v
        tracks[i] = project_camera(truth, m)[0]
    reg = register_depths(views, tracks, tolerance=0.04)
    xy = np.c_[np.full(18, 12.0), np.linspace(35, 109, 18)]
    mask = abs(x) <= radius
    mask[10] = False
    mask[11] = True
    rows = np.r_[10, 11, xy[:, 1].astype(int)]
    rim = Outline.from_mask(views[0].camera, mask, rows, side="left")
    assert not rim.weights[:2].any() and rim.weights[2:].all()
    rim = Outline.from_mask(views[0].camera, mask, rows[2:], side="left")
    v, f = arc(67, 30, 0.53)

    def fit(curves):
        return reconstruct_sheet(
            reg,
            v,
            f,
            [0.065, 0.038],
            outlines=curves,
            stride=2,
            tolerance=0.12,
            limit=0.18,
            screen=0.14,
            iterations=2,
        )["target"]

    a = fit([])
    b = fit([rim])
    print("outline px", error(a.vertices, f, rim), error(b.vertices, f, rim))
    assert error(b.vertices, f, rim) < 0.3 * error(a.vertices, f, rim)
    visible = b.support >= 2
    assert visible.sum() > 250
    assert (
        np.median(abs(np.linalg.norm(b.vertices[visible, :2], axis=1) - radius)) < 0.018
    )
    assert (b.support == 0).any()
    np.testing.assert_array_equal(b.faces, f)
    p, t = arc(57, 21, 0.555)

    def move(**opts):
        return transfer_multiscale(
            p,
            t,
            b,
            [0.105, 0.065, 0.042],
            regions={"skin": 1.0},
            radius=0.18,
            limit=0.09,
            outlines=[rim],
            pins=[0, 1],
            **opts,
        )

    out = move()
    q = out["positions"]
    assert len(out["report"]["bands"]) == 3
    assert error(q, t, rim) < 0.3 * error(p, t, rim)
    np.testing.assert_array_equal(q[:2], p[:2])
    np.testing.assert_array_equal(out["faces"], t)
    assert inspect_surface(p, q, t, min_normal_dot=0.8)["within_bounds"]
    assert transfer_detail_error(p, t, q, scale=0.025)["fine_rms"] < 0.004
    rejected = move(detail_guard=(0.04, 0.0))
    assert rejected["report"]["status"] == "detail_rejected"
    assert rejected["report"]["bands"][0]["scale"] == 0.105
    np.testing.assert_array_equal(rejected["positions"], p)
    with np.testing.assert_raises(ValueError):
        transfer_multiscale(
            p, t, b, [0.1, 0.2], regions={"skin": 1.0}, radius=0.18, limit=0.1
        )
    print(out["report"], error(q, t, rim))


if __name__ == "__main__":
    test_rim()
    test_sheet()
