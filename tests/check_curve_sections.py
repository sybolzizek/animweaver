"""Cross-section transport, masked fits, continuous displacement and joint solving."""

from dataclasses import replace
import numpy as np
from operators.surface_edit import (
    track_internal_curves,
    track_curve_sections,
    refine_curve_sections,
    reconstruct_sheet,
    inspect_surface,
)
from operators.surface_edit.curve_sections import _walk
from check_depth_fusion import plane, fixture
from check_internal_curves import views
from operators.surface_edit.ablation import material_error_maps


def test_sections():
    p, f = plane()
    reg, gray = fixture()
    v = views(p, f, reg, gray)
    maps = material_error_maps(
        p, p + [0.03, 0, 0.04], f, v[0].hits.camera, gray[0].shape
    )
    for name, distance in zip(("point", "tangent", "plane"), (0.05, 0.03, 0.04)):
        field = maps[name]
        assert np.isfinite(field).any()
        np.testing.assert_allclose(field[np.isfinite(field)], distance)
    curve = track_internal_curves(p, f, v, 0, {"line": [[40, 82], [120, 82]]})["line"]
    sec = track_curve_sections(p, f, v, [curve], width=0.12)
    assert (sec.confidence > 0).mean() > 0.9
    np.testing.assert_allclose(np.linalg.det(sec.frames), 1)
    xyz = sec.rows @ p - sec.origins[sec.station]
    pos = np.einsum("nji,nj->ni", sec.frames[sec.station], xyz)
    np.testing.assert_allclose(pos[:, 1], sec.offset, atol=1e-10)
    np.testing.assert_allclose(pos[:, [0, 2]], 0, atol=1e-10)
    assert sec.rows.data.min() >= 0
    np.testing.assert_allclose(sec.rows.sum(1), 1)
    # An affine profile survives every scale. Gaps cannot blend opposite sides.
    fit = replace(sec, local_delta=np.outer(sec.offset, [2.0, 1.0, 3.0]) + 1)
    np.testing.assert_allclose(fit.profile(0.04), fit.local_delta)
    jump = replace(
        sec,
        confidence=(sec.offset != 0).astype(float),
        local_delta=np.outer(np.sign(sec.offset), [1.0, 0.0, 0.0]),
    )
    np.testing.assert_allclose(jump.profile(0.1), jump.local_delta)
    noise = replace(
        sec, local_delta=np.outer((-1.0) ** np.arange(len(sec.offset)), [1.0, 0.0, 0.0])
    )
    assert np.linalg.norm(noise.profile(0.07)) < np.linalg.norm(noise.profile(0.005))
    # Try the same surface estimate through both solver entry points.
    opts = dict(falloff=0.16, limit=0.08, pins=[312])
    initial = p + [0.0, 0.001, 0.0]
    q = refine_curve_sections(p, f, sec, [0.055, 0.024], initial=initial, **opts)
    mesh = q["positions"]
    locked = q["mobility"] == 0
    assert locked[312] and locked.sum() > 50
    np.testing.assert_array_equal(mesh[locked], initial[locked])
    assert np.median((sec.rows @ (mesh - p))[:, 1]) > 0.017
    adjacent = (q["observed"] == 0) & ~locked
    assert np.max((mesh - initial)[adjacent, 1]) > 0.001
    assert inspect_surface(p, mesh, f, strict=False)["within_bounds"]
    joint = reconstruct_sheet(
        reg,
        p,
        f,
        [0.055, 0.024],
        curve_sections=sec,
        tolerance=0.06,
        limit=0.08,
        vector_motion=True,
        iterations=2,
    )
    assert joint["history"][-1]["section_samples"] == np.sum(sec.confidence > 0)
    assert np.median((sec.rows @ (joint["target"].vertices - p))[:, 1]) > 0.01
    with np.testing.assert_raises(ValueError):
        refine_curve_sections(initial, f, sec, [0.055], **opts)
    with np.testing.assert_raises(ValueError):
        track_curve_sections(p, f[::-1], v, [curve], width=0.12)
    masks = {k: replace(t, target_region=1.0 if k == 0 else 0.0) for k, t in v.items()}
    masked = track_curve_sections(p, f, masks, [curve], width=0.12)
    assert not masked.confidence.any()
    with np.testing.assert_raises(ValueError):
        refine_curve_sections(p, f, masked, [0.055], **opts)


def test_walk():
    # A neighboring disconnected layer must never fill an open boundary.
    p = np.array(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.2],
            [-1.0, 0.4, 0.01],
            [1.0, 0.4, 0.01],
            [0.0, 2.0, 0.01],
        ]
    )
    f = np.array([[0, 1, 2], [3, 4, 5]])
    incident = [{i // 3} for i in range(6)]
    walk = list(
        _walk(p, f, incident, [0], np.array([0.0, 0.5, 0.1]), np.eye(3), 0.1, 12, 1)
    )
    assert len(walk) == 5
    for d, tri, bary in walk:
        np.testing.assert_allclose(
            bary @ p[tri], [0, 0.5 + d, 0.1 + 0.2 * d], atol=1e-10
        )


if __name__ == "__main__":
    test_walk()
    test_sections()
    print("curve sections OK")
