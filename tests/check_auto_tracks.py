"""Camera-calibrated stereo. No target mesh or corresponding pixels enter matching."""

from dataclasses import replace

import cv2
import numpy as np

from operators.surface_edit import (
    GraphLevel,
    Regions,
    TrackView,
    fit_regions,
    match_surface,
    observe_vertices,
)
from operators.surface_edit.projection import project_camera

x, y = np.meshgrid(np.arange(-11.0, 12), np.arange(-9.0, 10))
p = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
idx = np.arange(len(p)).reshape(x.shape)[:-1, :-1].ravel()
f = np.vstack([idx[:, None] + [0, 1, 24], idx[:, None] + [0, 24, 23]])
shape = (132, 152)
v, u = np.indices(shape, dtype="f")
noise = np.random.default_rng(77).integers(0, 256, shape, dtype=np.uint8)
texture = cv2.GaussianBlur(noise, (5, 5), 0.86)
delta = np.array([0.4, -0.2, 1.0])
views = {}
atlas = Regions(len(p), f)
atlas.define("panel")
for name, cs, sn in [("front", 1.0, 0.0), ("oblique", 0.8, 0.6), ("other", 0.8, -0.6)]:
    cam = np.array([[5 * cs, 0, -5 * sn, 76], [0, 5, 0, 66], [0, 0, 0, 1.0]])
    plane = np.dstack([(u - 76) / (5 * cs), (v - 66) / 5, np.zeros(shape)])
    hits = observe_vertices(
        p,
        f,
        dict(camera=cam, Position=plane),
        visible=np.ones(shape, bool),
        tolerance=0.001,
    )
    shift = (cam[:, :3] @ delta).astype("f")

    def render(dx, dy):
        return cv2.remap(texture, (u - 76 - dx) / cs + 76, v - dy, cv2.INTER_LINEAR)

    target = render(*shift[:2])
    views[name] = TrackView(hits, render(0.0, 0.0), target, target_region=(u > 40))
    atlas.record("panel", name, hits, 1.0)
# Test geometry on automatic tracks, including a target without a usable render.
a, b, c = views.values()
triple = match_surface(p, f, views)
assert triple["report"]["three_or_more"] > 180
dupe = match_surface(p, f, dict(front=a, oblique=b, duplicate=a))
assert dupe["report"]["three_or_more"] == 0
blind = replace(b, source=np.full(shape, 128, np.uint8))
result = match_surface(p, f, dict(front=a, oblique=blind))
print(result["report"])
assert result["report"]["anchors"]["oblique"] == 0
assert result["report"]["accepted"] > 240
for match in result["matches"]:
    cam, ids, _, t, w = match.correspondences()
    assert match.table().shape == (len(t), 6)
    truth = project_camera(p[ids[:, 0]] + delta, cam)[0]
    error = np.linalg.norm(t - truth, axis=1)
    print("median / p95 px", np.percentile(error, [50, 95]))
    assert np.percentile(error, 95) < 0.35
    assert (t[:, 0] > 40).all() and (w > 0).all() and (w <= 1).all()
# A scaled prior is applied once, even though matching runs in both directions.
soft = match_surface(
    p, f, dict(front=a, oblique=replace(blind, target_region=0.8 * (u > 40)))
)
common = (soft["confidence"] > 0) & (result["confidence"] > 0)
assert common.sum() > 200
assert np.isclose(
    np.median(soft["confidence"][common] / result["confidence"][common]), 0.8, atol=0.01
)
# A perspective camera with a shifted optical center and a Z-dependent image scale.
cam = np.array([[250.0, 0, 76 - 125, 3800], [0, 250.0, 66.0, 3300], [0, 0, 1.0, 50.0]])
plane = np.dstack([(u - 76) / 5, (v - 66) / 5, np.zeros(shape)])
persp_hits = observe_vertices(
    p,
    f,
    dict(camera=cam, Position=plane),
    visible=np.ones(shape, bool),
    tolerance=0.001,
)
mx = 76 + ((u - 76) * 51 + 125) / 50 - 2
my = 66 + (v - 66) * 51 / 50 + 1
persp = TrackView(
    persp_hits, np.zeros(shape, np.uint8), cv2.remap(texture, mx, my, cv2.INTER_LINEAR)
)
mixed = match_surface(p, f, dict(front=a, perspective=persp))
table = mixed["matches"][1].table()
assert len(table) > 200
expected = project_camera(p[table[:, 0].astype(int)] + delta, cam)[0]
assert np.percentile(np.linalg.norm(table[:, 3:5] - expected, axis=1), 95) < 0.3
levels = [GraphLevel(4, 0.12, 0.015, 3), GraphLevel(1.4, 0.09, 0.01, 3)]
fit = fit_regions(p, f, atlas, "panel", result["matches"], levels, noise_px=0.12)
print(fit["report"])
assert fit["report"]["status"] == "accepted"
assert fit["report"]["min_normal_dot"] >= 0.5 - 1e-9
active = result["confidence"] > 0
assert np.array_equal(fit["positions"][~active], p[~active])
assert (
    np.median(np.linalg.norm(fit["positions"][active] - p[active] - delta, axis=1))
    < 0.25
)
for peer in [
    a,
    replace(b, target_region=0.0),
    replace(b, target=np.zeros(shape, np.uint8)),
    replace(blind, target=np.roll(b.target, 18, axis=0)),
]:
    r = match_surface(p, f, dict(front=a, oblique=peer))
    assert r["report"]["accepted"] == 0, r["report"]
    assert (
        fit_regions(p, f, atlas, "panel", r["matches"], levels)["report"]["status"]
        == "no_consensus"
    )
with np.testing.assert_raises(ValueError):
    match_surface(p + delta, f, views)
print("automatic reference correspondence and confidence passed")
