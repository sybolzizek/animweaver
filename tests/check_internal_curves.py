"""Ordered material strokes, independent visibility and shared surface constraints."""

from dataclasses import replace
import numpy as np
import cv2
from operators.surface_edit import (
    observe,
    TrackView,
    ProfileFeatures,
    track_internal_curves,
    reconstruct_sheet,
)
from operators.surface_edit.internal_curves import _curve_terms, _stroke
from check_depth_fusion import fixture, plane


def views(p, f, reg, gray):
    out = {}
    for k, v in reg["views"].items():
        img = gray[k]
        h = observe(p, f, v.camera, img.shape)
        out[k] = TrackView(
            h,
            img,
            cv2.warpAffine(
                img, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 3.0]]), img.shape[::-1]
            ),
        )
    return out


def test_internal():
    from operators.surface_edit.ablation import material_error

    r = material_error([[0, 0, 0]], [[3, 0, -4]], [[0, 0, 2]], units=2.0)
    np.testing.assert_allclose(
        [r[k][0] for k in ("point", "plane", "tangent")], [10, 8, 6]
    )
    p, f = plane()
    reg, gray = fixture()
    v = views(p, f, reg, gray)
    path = {"wave": [[40, 82], [61, 73], [80, 82], [101, 74], [120, 82]]}
    settings = ProfileFeatures(span_px=4, prominence_px=0.6)
    curve = track_internal_curves(p, f, v, 0, path, features=settings)["wave"]
    assert (curve.support >= 2).mean() > 0.7
    # Material samples lift and project at the same screen coordinates.
    np.testing.assert_allclose(curve.points(p)[:, 2], 0)
    rows = list(_curve_terms(p, curve))
    assert {"point", "extrema", "curvature"} == {r[-1] for r in rows}
    # Differentiate through both triangle binding and the moving projected edge.
    q = p + np.array([0.00031, 0.0002, -0.0001])
    d = np.random.default_rng(117).normal(size=p.shape)
    for (M, _, _, _, kind), a, b in zip(
        _curve_terms(q, curve),
        _curve_terms(q + 1e-7 * d, curve),
        _curve_terms(q - 1e-7 * d, curve),
        strict=True,
    ):
        np.testing.assert_allclose(
            M @ d.ravel(), (a[1] - b[1]) / 2e-7, atol=1e-4, rtol=2e-5, err_msg=kind
        )
    opts = dict(tolerance=0.06, limit=0.08, vector_motion=True, iterations=2)
    result = reconstruct_sheet(
        reg, p, f, [0.055, 0.024], internal_curves=[curve], **opts
    )
    assert result["history"][-1]["internal_point_rows"] > 0
    shift = curve.points(result["target"].vertices) - curve.points(p)
    assert np.median(shift[:, 1]) > 0.018
    with np.testing.assert_raises(ValueError):
        reconstruct_sheet(reg, p + 0.0001, f, [0.04], internal_curves=[curve], **opts)
    with np.testing.assert_raises(ValueError):
        track_internal_curves(p, f[::-1], v, 0, path)
    # Suppress masked samples in every view. Single-view observations cannot drive the fit.
    masked = {
        k: replace(t, target_region=(1.0 if k == 0 else 0.0)) for k, t in v.items()
    }
    rejected = track_internal_curves(p, f, masked, 0, path)["wave"]
    assert not rejected.support.any() and not list(_curve_terms(p, rejected))
    missing = np.ones(gray[0].shape, bool)
    missing[:, 77:84] = False
    v[0] = replace(
        v[0], hits=observe(p, f, reg["views"][0].camera, gray[0].shape, visible=missing)
    )
    split = track_internal_curves(p, f, v, 0, path, features=settings)["wave"]
    cols = _stroke(path["wave"])[:, 0]
    assert not split.support[(cols >= 77) & (cols < 84)].any()
    assert (split.support >= 2).sum() > 40
    print("internal", len(curve.ids), sum(curve.support >= 2), result["history"][-1])


if __name__ == "__main__":
    test_internal()
