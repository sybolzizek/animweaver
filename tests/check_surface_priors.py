"""Analytic, untextured, curved surface under calibrated orthographic cameras."""

from dataclasses import replace
import numpy as np
from operators.surface_edit import (
    observe_vertices,
    GeometryView,
    GraphLevel,
    estimate_relief,
    fit_relief,
    moge_geometry,
)
from operators.surface_edit.relief import _align
from operators.surface_edit.tracks import VertexTracks


class Export:
    def run(self, names, inputs):
        assert names == ["points", "normal", "mask"]
        image = inputs["image"]
        assert image.dtype == np.float32 and image.min() >= 0 and image.max() <= 1
        points = image.transpose(0, 2, 3, 1)
        n = np.zeros_like(points)
        n[..., 2] = -1
        n[..., 0] = np.linspace(-0.8, 0.8, points.shape[2])
        n /= np.linalg.norm(n, axis=3, keepdims=True)
        return points, n, np.ones(points.shape[:3])


test_rgb = np.tile(np.arange(9, dtype=np.uint8)[None, :, None], (8, 1, 3))
packet = moge_geometry(Export(), test_rgb, mirror=True)
np.testing.assert_allclose(packet["confidence"], 1.0, atol=1e-5)
np.testing.assert_allclose(packet["depth"], test_rgb[:, :, 2] / 255.0)

x, y = np.meshgrid(np.arange(-12.0, 13), np.arange(-10.0, 11))
p = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
i = np.arange(len(p)).reshape(x.shape)[:-1, :-1].ravel()
f = np.vstack([i[:, None] + [0, 1, 26], i[:, None] + [0, 26, 25]])


def height(x, y):
    return -0.8 * np.exp(-((x - 1) ** 2 + y**2) / 24)


truth = p.copy()
truth[:, 2] = height(*p[:, :2].T)
views = {}
v, u = np.indices((161, 181), dtype=float)
for key, c, s in [("front", 1.0, 0.0), ("angle", 0.8, 0.6), ("other", 0.8, -0.6)]:
    axes = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    cam = np.array([[6 * c, 0, -6 * s, 90], [0, 6, 0, 80], [0, 0, 0, 1.0]])
    # Source hits are on the plane. Solve ray/target intersections independently.
    a, b = (u - 90) / (6 * c), (v - 80) / 6
    hits = observe_vertices(
        p,
        f,
        dict(camera=cam, Position=np.dstack([a, b, 0 * a])),
        visible=np.ones_like(a, bool),
        tolerance=1e-5,
    )
    X = a
    for _ in range(15):
        X = a + s / c * height(X, b)
    z = height(X, b)
    normal = np.dstack([-z * (X - 1) / 12, -z * b / 12, -np.ones_like(z)]) @ axes.T
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    views[key] = GeometryView(hits, X * s + z * c, normal, relative=False)


def estimate(**v):
    return estimate_relief(p, f, v, tolerance=0.12, max_offset=1.0)


a, b, c = views.values()
field = estimate(a=a, b=b)
hard = estimate_relief(
    p, f, views, tolerance=0.12, max_offset=0.1, diagnostic_masks=True
)
soft = estimate_relief(
    p, f, views, tolerance=0.12, max_offset=0.1, diagnostic_masks=True, soft_offset=True
)
over = hard.gates["over_limit"]
assert over.any() and not hard.weight[over].any()
assert np.all(soft.weight[over] > 0) and np.max(abs(soft.offset)) <= 0.1
assert np.max(abs(soft.raw_offset[over])) > 0.5
assert not estimate_relief(
    p, f, dict(a=a, b=a), tolerance=0.12, max_offset=0.1, soft_offset=True
).weight.any()
assert not estimate_relief(
    p,
    f,
    dict(a=a, b=replace(b, normals=-b.normals)),
    tolerance=0.12,
    max_offset=0.1,
    soft_offset=True,
).weight.any()
assert field.report["supported"] > 490
assert not estimate(a=a, b=a).weight.any()
assert not estimate(a=a, b=replace(b, confidence=0.0)).weight.any()
assert not estimate(a=a, b=replace(b, depth=b.depth + 1)).weight.any()
assert not estimate(a=a, b=replace(b, normals=-b.normals)).weight.any()
assert not estimate(a=a, b=replace(b, relative=True, depth=-b.depth)).weight.any()
z = b.depth.ravel()
np.testing.assert_allclose(_align(z * 3 - 4, z, np.ones(len(z))), [1 / 3, 4 / 3])
assert _align(np.ones(30), np.arange(30.0), np.ones(30)) is None
assert _align(np.arange(30.0), -np.arange(30.0), np.ones(30)) is None
options = dict(
    regions={"center": (abs(p[:, 0]) < 10) & (abs(p[:, 1]) < 9)},
    limit=1.0,
    pins=[0],
    levels=[GraphLevel(4.0, 0.2, 0.005, 3), GraphLevel(1.0, 0.08, 0.005, 3)],
)
fit = fit_relief(p, f, field, **options, holdout=c)
q = fit["positions"]
print(fit["report"])
assert fit["report"]["status"] == "accepted"
assert fit["report"]["holdout"]["regions"]["center"]["status"] == "passed"
with np.testing.assert_raises(ValueError):
    fit_relief(p, f, field, **options, holdout=a)
for bad, reason in [
    (replace(c, depth=c.depth + 2), "regressed"),
    (replace(c, confidence=0.0), "insufficient_support"),
]:
    veto = fit_relief(p, f, field, **options, holdout=bad)
    assert veto["report"]["status"] == "holdout_rejected"
    assert veto["report"]["holdout"]["regions"]["center"]["status"] == reason
    assert np.array_equal(veto["positions"], p)
assert fit["report"]["trial"]["normal_deg"] < fit["report"]["before"]["normal_deg"]
assert np.linalg.norm(q - truth) < 0.18 * np.linalg.norm(p - truth)
assert np.array_equal(q[abs(p[:, 0]) >= 10], p[abs(p[:, 0]) >= 10])
assert np.allclose(q[0], p[0])
held = estimate(a=a, b=c)


def loss(x):
    return np.mean(abs(held.offset - ((x - p) * held.normal).sum(1)))


print("independent pair residual", loss(p), loss(q))
assert loss(q) < 0.2 * loss(p)
anchored = VertexTracks(a.hits, a.hits.uv.copy(), np.ones(len(a.hits.ids)))
test = fit_relief(p, f, field, **dict(options, limit=0.15), matches=[anchored])
assert test["report"]["status"] == "accepted"
assert np.max(np.linalg.norm(test["positions"] - p, axis=1)) <= 0.150001
with np.testing.assert_raises(ValueError):
    fit_relief(q, f, field, **options)
print("depth calibration, normals, visibility, repeated views, guard, anchors passed")
