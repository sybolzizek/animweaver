"""No external images, checkpoints or renderer required."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from operators.surface_edit.observations import mark, Regions, observe
from operators.surface_edit.adaptive import fit_regions
from operators.surface_edit.graph_fit import GraphLevel
from operators.surface_edit.projection import project_camera
from operators.surface_edit import observe_vertices, match_pixels, summarize

shape = (95, 121)
x, y = np.meshgrid(np.arange(-12.0, 13), np.arange(-10.0, 11))
p = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
base = np.arange(len(p)).reshape(x.shape)[:-1, :-1].ravel()
f = np.concatenate([base[:, None] + [0, 1, 26], base[:, None] + [0, 26, 25]])
a = np.array([[3.0, 0, 0, 60], [0, -3, 0, 47], [0, 0, 0, 1.0]])
b = a.copy()
b[0, :3] = (2.4, 0, -1.8)
z = p[:, 2].copy()
z[:] = 1.8 * np.exp(-((p[:, 0] - 2) ** 2 + (p[:, 1] + 1) ** 2) / 10)
goal = p.copy()
goal[:, 2] = z
atlas = Regions(len(p), f)
atlas.define("panel")
atlas.define("raised edge", parent="panel")
atlas.define("弧线", parent="panel")
hits = []
observations = []


def target(h, points):
    im = np.full((*shape, 2), np.nan)
    x, y = h.xy.T
    im[y, x] = project_camera((points[h.ids] * h.bary[:, :, None]).sum(1), h.camera)[0]
    return im


for view, m in [("a", a), ("b", b)]:
    visible = np.ones(shape, bool)
    visible[:, :39] = False
    h = observe(p, f, m, shape, visible=visible, front_sign=-1)
    hits.append(h)
    atlas.record("panel", view, h, 1.0)
    atlas.record("raised edge", view, h, 0.0)
    mask = mark(shape, [[60, 47]], kind="point", radius=26, feather=4)
    atlas.record("raised edge", view, h, mask)
    atlas.record("弧线", view, h, mark(shape, [[43, 47], [60, 44], [80, 47]], radius=4))
    observations.append((h, target(h, goal), 1.0))
    assert np.isnan(h.project(np.ones(len(p)))[:, :39]).all()
assert atlas.field("panel")["views"].max() == 2
assert atlas.field("raised edge")["value"][len(p) // 2] > 0.99
assert atlas.field("弧线")["value"][len(p) // 2] > 0.85
with TemporaryDirectory() as folder:
    file = Path(folder) / "semantics.npz"
    atlas.save(file)
    saved = Regions.load(file, len(p), f)
    assert saved.summary("弧线") == atlas.summary("弧线")
    with np.testing.assert_raises(ValueError):
        Regions.load(file, len(p), f[::-1])
levels = [
    GraphLevel(5, 0.3, 0.02, 3),
    GraphLevel(2, 0.12, 0.015, 3),
    GraphLevel(0.95, 0.09, 0.02, 3),
]


def fit(obs, **kwargs):
    return fit_regions(
        p, f, atlas, "raised edge", obs, levels, noise_px=0.12, pins=[220], **kwargs
    )


result = fit(observations)
report = result["report"]
print(report)
assert report["status"] == "accepted"
assert report["levels"][-1]["active"] < report["levels"][0]["active"]
assert np.linalg.norm(result["positions"] - goal) < 0.18 * np.linalg.norm(goal - p)
assert np.array_equal(result["positions"][220], p[220])
assert np.array_equal(result["positions"][p[:, 0] < -9], p[p[:, 0] < -9])
assert fit(observations[:1])["report"]["status"] == "no_consensus"
assert fit([observations[0]] * 2)["report"]["status"] == "no_consensus"
assert fit([(h, target(h, p), 1.0) for h in hits])["report"]["status"] == "within_noise"
bad = observations[1][1].copy()
bad[:, :, 1] += 8
assert fit([observations[0], (hits[1], bad, 1.0)])["report"]["status"] == "no_consensus"
# Foreground shell wins over a back layer. No support is not a negative vote.
shell = np.vstack([p, p + [0, 0, -2.0]])
faces = np.vstack([f, f + len(p)])
hit = observe(shell, faces, a, shape)
assert hit.ids.max() < len(p)
region = Regions(len(shell), faces)
region.define("soft")
region.record("soft", "front", hit, 0.4, confidence=0.5)
assert not region.field("soft")["support"][len(p) :].any()
assert np.isclose(region.field("soft")["value"][50], 0.4)
guide = np.zeros((50, 50))
guide[12:38, 12:38] = 1
snap = mark(
    guide.shape,
    [[10, 10], [39, 10], [39, 39], [10, 39]],
    kind="polygon",
    guide=guide,
    snap=4,
)
assert snap[25, 25] > 0.99 and snap[10, 25] < 0.1
# Dense vertices straddling a partly covered pixel need subpixel flow.
grid = np.indices(shape)[::-1].transpose(1, 2, 0)
plane = np.dstack([(grid[:, :, 0] - 60) / 3, (47 - grid[:, :, 1]) / 3, np.zeros(shape)])
layers = dict(Position=plane, camera=a, objects={"panel": 3})
layers["Object Index"] = np.where(grid[:, :, 0] < 45, 0.0, 3.0)
fine = shell.copy()
fine[:, 0] += 0.13
high = observe_vertices(
    fine, faces, layers, visible=layers["Object Index"] == 3, tolerance=0.001
)
assert high.ids.max() < len(p) and high.uv[:, 0].min() >= 45
assert np.allclose(high.correspondences(grid + 0.33)[3], high.uv + 0.33)
assert np.nanmax(high.project(np.ones(len(fine)))) == 1
assert summarize(layers, grid[:, :, 0] < 45)["foreground"] == 0
assert summarize(layers, grid[:, :, 0] >= 45)["objects"]["panel"] > 0
zero = np.zeros(shape)
assert not len(high.correspondences(grid, confidence=zero)[1])
texture = np.random.default_rng(859).integers(0, 255, shape, dtype="uint8")
target_map = np.roll(texture, 2, axis=1)
_, dest, conf = match_pixels(
    hits[0], texture, target_map, source_region=1.0, target_region=grid[:, :, 0] < 70
)
keep = conf > 0.5
assert keep.sum() > 500 and dest[keep, 0].max() < 70
assert np.allclose(np.median((dest - grid)[keep], axis=0), [2, 0], atol=0.1)
with np.testing.assert_raises(ValueError):
    fit_regions(p + [1.0, 0, 0], f, atlas, "panel", observations, levels)
with np.testing.assert_raises_regex(ValueError, "stale source geometry"):
    fit_regions(p + [0, 0, 1.0], f, atlas, "panel", observations[:1], levels)
print(
    "open regions, cache, visibility, snapping, multiview conflict and free-form fit passed"
)
