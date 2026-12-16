"""Subpixel profile gradients, missing scanlines and a slidable outline fit."""

import numpy as np
from operators.surface_edit import Outline, ProfileFeatures, reconstruct_sheet
from operators.surface_edit.profile_features import profile_rows
from operators.surface_edit.graph_fit import _section_rows
from operators.surface_edit.graph import _graph, _block
from check_depth_fusion import fixture, plane


def test_feature_derivative():
    t = np.arange(120.0)
    goal = np.c_[5 * np.sin(t * 0.15), t]
    n = np.tile([1.0, 0.0], (len(t), 1))
    keep = np.delete(np.arange(len(t)), [59, 60, 61])
    w = np.linspace(0.3, 1, len(t))
    settings = ProfileFeatures(span_px=5.0)

    def run(delta):
        return list(profile_rows(goal, n, keep, delta, w, settings))

    x = np.sin(0.3 * t[keep])
    d = np.cos(0.26 * t[keep])
    rows = run(x)
    assert {r[3] for r in rows} == {"curvature", "extrema"}
    for (A, e, wt, k), (_, plus, _, _), (_, minus, _, _) in zip(
        rows, run(x + 1e-5 * d), run(x - 1e-5 * d)
    ):
        np.testing.assert_allclose(A @ d, (plus - minus) / 2e-5, atol=2e-7)
        assert (wt > 0).all()
        touched = keep[A.indices]
        assert np.all(touched < 59) or np.all(touched > 61)
    for A, e, wt, k in run(np.zeros_like(x)):
        np.testing.assert_allclose(e, 0, atol=1e-12)
    with np.testing.assert_raises(ValueError):
        ProfileFeatures(span_px=0.0)
    with np.testing.assert_raises(ValueError):
        n[0] = [-1.0, 0.0]
        run(x)


def test_sliding():
    p, f = plane()
    p[:, 0] += 0.04 * np.sin(11 * p[:, 1])
    m = np.array(
        [[100.0, 0.0, 0.0, 81.0], [0.0, 100.0, 0.0, 80.0], [0.0, 0.0, 0.3, 1.0]]
    )
    lines = np.arange(35.0, 126.0) + 0.33
    xy = np.c_[130.0 + 4 * np.sin(0.11 * (lines - 80)), lines]
    n = np.tile([1.0, 0.0], (len(lines), 1))
    w = np.ones(len(lines))
    w[36:39] = 0.0
    xy[36:39] = np.nan
    edges = _graph(p, f)[2]

    def evaluate(v):
        ids, pair, J, e = _section_rows(v, m, edges, xy, n, w)
        return _block(pair, J, len(p)), list(
            profile_rows(xy, n, ids, e[:, 0], w, ProfileFeatures(span_px=4))
        )

    d = np.random.default_rng(31).normal(size=p.shape)
    M, items = evaluate(p)
    assert items
    for (A, _, _, _), (_, plus, _, _), (_, minus, _, _) in zip(
        items, evaluate(p + 1e-7 * d)[1], evaluate(p - 1e-7 * d)[1]
    ):
        np.testing.assert_allclose(
            A @ M @ d.ravel(), (plus - minus) / 2e-7, rtol=1e-5, atol=2e-5
        )


def test_fit():
    p, f = plane()
    reg, images = fixture()
    y, x = np.indices((161, 161))
    mask = (x < 139.0 + 3 * np.cos(0.16 * y)) & (x > 20)
    mask[81] = False
    outline = Outline.from_mask(
        reg["views"][0].camera,
        mask,
        np.arange(34, 127),
        side="right",
        pixel_edges=True,
        features=ProfileFeatures(),
    )
    assert outline.weights[81 - 34] == 0
    assert outline.pixels[0, 0] % 1 == 0.5
    result = reconstruct_sheet(
        reg,
        p,
        f,
        [0.06, 0.021],
        tolerance=0.06,
        limit=0.08,
        images=images,
        vector_motion=True,
        outlines=[outline],
        iterations=2,
    )
    assert result["history"][-1]["curvature_rows"] > 0
    assert result["history"][-1]["extrema_rows"] > 0
    assert np.std(result["target"].vertices[p[:, 0] > 0.47, 0]) > 0.007
    print(result["history"][-1])


if __name__ == "__main__":
    test_feature_derivative()
    test_sliding()
    test_fit()
