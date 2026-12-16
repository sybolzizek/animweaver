"""Cross-modal anchors, soft region transport and bounded geodesic support."""

from dataclasses import replace
import cv2
import numpy as np
from operators.surface_edit import (
    FeatureGrid,
    TrackView,
    match_surface,
    fit_regions,
    GraphLevel,
    Regions,
    observe_vertices,
    region_alignment,
)
from operators.surface_edit.descriptors import feature_anchors
from operators.surface_edit.adaptive import _extend

rng = np.random.default_rng(135)
x, y = np.meshgrid(np.arange(-8.0, 9), np.arange(-7.0, 8))
p = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
i = np.arange(len(p)).reshape(x.shape)[:-1, :-1].ravel()
f = np.vstack([i[:, None] + [0, 1, 18], i[:, None] + [0, 18, 17]])
shape = (104, 116)
v, u = np.indices(shape, dtype="f")
texture = cv2.GaussianBlur(rng.integers(0, 256, shape, dtype=np.uint8), (5, 5), 0.9)
grid = rng.standard_normal((*shape, 8)).astype("f")
mask = (u > 13) & (u < 98) & (v > 12) & (v < 91)
a = {"plate": mask, "missing": mask * 0}
b = {key: np.roll(z, 2, axis=1) for key, z in a.items()}
assert region_alignment(a, b) == {"plate": {"shift": [2.0, 0.0], "weight": 1.0}}
pair = (FeatureGrid(grid, a), FeatureGrid(np.roll(grid, 2, axis=1), b))
blank = FeatureGrid(np.ones_like(grid), a)
assert not feature_anchors(blank, blank, shape, 5)[1].any()
assert not feature_anchors(
    pair[0], FeatureGrid(grid, {"missing": mask, "plate": 0 * mask}), shape, 5
)[1].any()
with np.testing.assert_raises(ValueError):
    feature_anchors(blank, FeatureGrid(grid), shape, 5)
atlas = Regions(len(p), f)
atlas.define("plate")
views = {}
for name, cs, sn in [("A", 1.0, 0.0), ("B", 0.8, 0.6)]:
    cam = np.array([[5 * cs, 0, -5 * sn, 58], [0, 5, 0, 52], [0, 0, 0, 1.0]])
    plane = np.dstack([(u - 58) / (5 * cs), (v - 52) / 5, np.zeros(shape)])
    hit = observe_vertices(
        p,
        f,
        dict(camera=cam, Position=plane),
        visible=np.ones(shape, bool),
        tolerance=0.001,
    )
    target = cv2.remap(texture, (u - 58 - 2 * cs + sn) / cs + 58, v, cv2.INTER_LINEAR)
    atlas.record("plate", name, hit, 1.0)
    views[name] = TrackView(hit, np.zeros(shape, np.uint8), target)
assert not match_surface(p, f, views)["report"]["accepted"]
views["A"] = replace(views["A"], features=pair)
t = match_surface(p, f, views, travel=5)
print(t["report"])
assert t["report"]["feature_seeded"] == t["report"]["accepted"] > 130
assert np.array_equal(t["feature_seeded"], t["confidence"] > 0)
assert (
    np.percentile(
        np.linalg.norm(
            t["matches"][0].table()[:, 3:5] - t["matches"][0].table()[:, 1:3] - [2, 0],
            axis=1,
        ),
        95,
    )
    < 0.2
)
# An independently named, incompatible reference must veto even a strong patch.
other = FeatureGrid(np.ones_like(grid), {"different": mask})
veto = match_surface(
    p, f, dict(views, B=replace(views["B"], features=(other, other))), travel=5
)
assert veto["report"]["accepted"] == 0
assert veto["report"]["pairs"][0]["semantic_veto"] > 100
# Only the left side has measured points. A hard semantic seam at x=0 must stop propagation.
sparse = []
for match in t["matches"]:
    loc = p[match.hits.ids[:, 0], 0]
    sparse.append(replace(match, confidence=match.confidence * (loc == -2)))
fit = fit_regions(
    p,
    f,
    atlas,
    "plate",
    sparse,
    [GraphLevel(3, 0.15, 0.02, 3)],
    propagation=dict(
        radius=4.0, region_ids=(p[:, 0] >= 0).astype(int), domain=t["domain"]
    ),
)
print(fit["report"])
assert fit["report"]["status"] == "accepted"
assert np.all(~(fit["direct"] & fit["propagated"]))
assert fit["propagated"].sum() > 10
assert np.all(p[fit["propagated"], 0] < 0) and np.all(p[fit["propagated"], 0] > -6)
# A closed strip of unobserved or pinned vertices stops all paths.
support, _ = _extend(p, f, p[:, 0] == -2, p[:, 0] != -1, radius=6.0)
assert not support[p[:, 0] >= -1].any()
folded = p.copy()
sel = p[:, 0] >= 0
folded[sel, 2] = folded[sel, 0]
folded[sel, 0] = 0
support, _ = _extend(
    folded, f, p[:, 0] == -2, np.ones(len(p), bool), radius=6.0, min_cos=0.95
)
assert not support[sel].any()
print("feature tracks, region evidence, visibility, creases and boundaries passed")
