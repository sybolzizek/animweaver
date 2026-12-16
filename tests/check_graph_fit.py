"""Exercise geometry-only registration without any production assets."""

import numpy as np
from scipy import sparse as sp
from scipy.spatial import ConvexHull
from operators.surface_edit.bundle import bundle_fit, camera_matrix
from operators.surface_edit.projection import project_camera
from operators.surface_edit.graph_fit import section_matches
from operators.surface_edit.graph_fit import (
    GraphLevel,
    fit_graph,
    local_guard,
    view_system,
)
from operators.surface_edit.quality import inspect_surface

v = np.indices((10, 10)).reshape(2, -1).T
p = np.c_[v, np.zeros(len(v))]
f = np.array(
    [
        np.array(t) + 10 * i + j
        for i in range(9)
        for j in range(9)
        for t in [[0, 10, 1], [1, 10, 11]]
    ]
)
trial = p + [0, 0, 0.7]
trial[0] += [1.4, 1.5, 0]
safe, alpha = local_guard(p, f, p, trial)
assert alpha[0] < 1 and np.all(alpha[60:] == 1)
np.testing.assert_allclose(safe[60:], trial[60:])
inspect_surface(p, safe, f)
# A sharp pinch on a densely sampled patch with a large common translation
# must not trigger an expanding band of overstrained edges or leak to a
# separate sheet, even when it coincides in space.
patch = np.vstack([p, p]) * .1
links = np.vstack([f, f + len(p)])
proposed = patch + [0., 0., 1.]
proposed[54, 0] += .25
limited, factors = local_guard(patch, links, patch, proposed, repair_steps=1,
                               stretch=(.65, 1.58), area=.44)
assert factors[54] < 1.
np.testing.assert_array_equal(limited[len(p):], proposed[len(p):])
inspect_surface(patch, limited, links, min_edge_ratio=.65, max_edge_ratio=1.58,
                min_area_ratio=.44)
cams = [
    np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]),
    np.array([[0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]),
]
goal = p.copy()
goal[:, 2] = 0.08 * p[:, 0] + 0.2 * np.sin(p[:, 1] * 0.5) * p[:, 0] / 10
ids = np.arange(len(p))[:, None]
obs = [(m, ids, np.ones_like(ids), goal @ m[:2, :3].T, 1.0) for m in cams]
levels = [GraphLevel(4, 1, 0.02), GraphLevel(1.6, 0.3, 0.02)]
result = fit_graph(
    p,
    f,
    lambda q, _: view_system(q, f, obs),
    levels,
    mobility=(p[:, 0] > 0).astype(float),
)
assert np.linalg.norm(result["positions"] - goal) < np.linalg.norm(p - goal) * 0.12
np.testing.assert_array_equal(result["positions"][:10], p[:10])
assert result["history"][0]["controls"] < result["history"][-1]["controls"]
# Two geometrically coincident, disconnected sheets.
both = np.vstack([p, p])
two = fit_graph(
    both,
    np.vstack([f, f + len(p)]),
    lambda q, _: (sp.eye(p.size, both.size), (goal - q[: len(p)]).ravel()),
    levels,
)
np.testing.assert_allclose(two["positions"][len(p) :], p, atol=1e-10)
print("graph levels, ARAP, guard, pins and disconnected sheets passed")
# A front-facing plane and a perspective slice through a sloping edge.

camera = np.array([[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 1, 1.0]])
q = np.array([[1.0, 0, 0], [3.0, 3.0, 2.0]])
ii, e, w = section_matches(
    q, np.array([[0, 1]]), camera, [[1, 1], [1, 4]], [[1, 0], [1, 0]]
)
assert ii.tolist() == [0]
np.testing.assert_allclose(w, [[0.75, 0.25]])
j, r = view_system(q, [], [], sections=[(camera, e, [[1.0, 1.0]], [[1.0, 0.0]], 1)])
np.testing.assert_allclose(r, [-1])
np.testing.assert_allclose((j @ np.tile([1.0, 0, 0], 2)), [2 / 1.5])
# A common 12-unit transport must not disappear because one 1-unit edge folded.
shift = np.array([1.0, -2.0, 12.0])
trial = p + shift
trial[0, :2] += [1.5, 1.5]
fixed, weights = local_guard(p, f, p, trial, repair_steps=20)
inspect_surface(p, fixed, f)
np.testing.assert_allclose(fixed[:, 2], 12)
assert np.sum(weights < 1) < 15
np.testing.assert_allclose(fixed[60:], trial[60:])
for repairs in (0, 20):
    direct, a = local_guard(p, f, p, trial, repair_steps=repairs)
    reverse, b = local_guard(
        p[::-1], len(p) - 1 - f, p[::-1], trial[::-1], repair_steps=repairs
    )
    np.testing.assert_allclose(reverse[::-1], direct, atol=1e-10)
    np.testing.assert_allclose(b[::-1], a, atol=1e-10)
print("local gradient repair preserves common motion")


# A moving, slanted edge has a sliding intersection even for vertical motion.
def test_section_derivative():
    points = np.array([[1.0, 0, 0], [6.0, 3, 2]])
    for m in (camera, cams[0]):

        def system(x):
            return view_system(
                x,
                [],
                [],
                sections=[(m.tolist(), [[0, 1]], [[2.0, 1]], [[1.0, 0]], 1.0)],
                cutoff=20,
            )

        jac, _ = system(points)
        masked, _ = view_system(
            points,
            [],
            [],
            contours=[(m, [[np.nan, np.nan]], 0, None)],
            sections=[
                (m, [[0, 1]], [[2, 1], [np.nan, np.nan]], [[1, 0], [0, 0]], [1, 0])
            ],
            cutoff=20,
        )
        np.testing.assert_allclose(masked.toarray(), jac.toarray())
        eps = 1e-6
        directions = np.eye(6).reshape(6, 2, 3) * eps
        numeric = [
            (system(points - d)[1] - system(points + d)[1]) / (2 * eps)
            for d in directions
        ]
        np.testing.assert_allclose(jac.toarray(), np.array(numeric).T, atol=1e-8)


def test_oblique_fit():
    # A biased oblique outline can drag internal landmarks despite a valid mesh.
    surface = p.copy() - [4.5, 4.5, 0]
    surface[:, 2] = 0.09 * surface[:, 0] ** 2 + 0.04 * surface[:, 1] ** 2
    front = np.array([[12.0, 0, 0, 100], [0, -12.0, 0, 100], [0, 0, 0, 1.0]])
    center = [100, 100]
    oblique = camera_matrix(front, center, [0, 0.65, 0, 0, 0, 0, 0])
    cameras = [front, oblique]
    pixels = np.stack([project_camera(surface, m)[0] for m in cameras])
    weights = np.ones_like(pixels)
    weights[1, 0] = 0
    pixels[1, 0] = np.nan
    seeds = np.array(cameras)
    seeds[:, 0, 3] += 3
    calibrated, _ = bundle_fit(
        surface,
        seeds,
        [center] * 2,
        pixels,
        weights,
        distance=100,
        pixel_sigma=0.2,
        perspective=False,
    )[-1]
    anchors = np.array([0, 43, 55, 66, 74])
    checks = [
        ((m, anchors[:, None], np.ones((5, 1)), px[anchors], w[anchors, 0]), 0.3)
        for m, px, w in zip(calibrated, pixels, weights)
    ]
    edge = np.column_stack((np.arange(90, 99), np.arange(91, 100)))
    goal = pixels[1, 91:99] + [8, 0]
    sections = [(calibrated[1], edge, goal, np.tile([1.0, 0], (8, 1)), 1.0)]

    def outline(x, _):
        return view_system(x, f, [], sections=sections, cutoff=20)

    def drift(x):
        return [
            np.linalg.norm(view_system(x, f, [obs], cutoff=100)[1])
            / np.sqrt(obs[-1].sum())
            for obs, _ in checks
        ]

    raw = fit_graph(surface, f, outline, levels)
    assert drift(raw["positions"])[1] > 6
    guarded = fit_graph(surface, f, outline, levels, checks=checks)
    assert all(max(drift(stage)) <= 0.301 for stage in guarded["stages"])
    assert any(row["scale"] < 1 for row in guarded["history"])
    np.testing.assert_allclose(
        guarded["history"][-1]["accepted_rms"], drift(guarded["positions"])
    )
    assert np.linalg.norm(outline(guarded["positions"], 0)[1]) < np.linalg.norm(
        outline(surface, 0)[1]
    )

    # Supplying the reliable pixels to the solve also gives it a better direction.
    def joint(x, _):
        return view_system(
            x, f, [obs for obs, _ in checks], sections=sections, cutoff=20
        )

    fit = fit_graph(surface, f, joint, levels, checks=checks)
    interior = drift(fit["positions"])
    edge_rms = np.linalg.norm(outline(fit["positions"], 0)[1]) / np.sqrt(len(goal))
    assert max(interior) < 0.1 and edge_rms < 0.2
    print("interior RMS", np.round(interior, 3), "edge RMS", round(edge_rms, 3))

    with np.testing.assert_raises(ValueError):
        fit_graph(surface, f, outline, levels, checks=[(checks[0][0], -1)])
    with np.testing.assert_raises(ValueError):
        view_system(surface, f, [(*checks[1][0][:-1], 1)])


test_section_derivative()
test_oblique_fit()


def test_graph_order_and_acceptance():
    anchors = [23, 56, 81]

    def run(order):
        ix = np.argsort(order)
        obs = [
            (
                cams[0],
                ix[anchors][:, None],
                np.ones((3, 1)),
                [[2, 4.3], [5.5, 6], [7, 1]],
                1,
            )
        ]
        fit = fit_graph(
            p[order],
            ix[f],
            lambda x, _: view_system(x, ix[f], obs),
            [GraphLevel(4, 0.4, 0.01)],
        )
        return fit["positions"][ix]

    np.testing.assert_allclose(
        run(np.arange(len(p))),
        run(np.random.default_rng(4).permutation(len(p))),
        atol=1e-10,
    )

    # A full Gauss-Newton step overshoots this target without folding any faces.
    mesh = np.array([[0.1, 0, 0], [2.1, 0, 0], [0.1, 2.0, 0]])

    def system(x, _):
        return sp.csr_matrix(([2 * x[0, 0]], ([0], [0])), shape=(1, x.size)), np.array(
            [1 - x[0, 0] ** 2]
        )

    res = fit_graph(mesh, [[0, 1, 2]], system, [GraphLevel(4, 1, 0.001, 1, 1)])
    row = res["history"][0]
    assert 0 < row["scale"] < 1 and row["accepted_residual"] < row["residual"]
    np.testing.assert_allclose(
        row["accepted_residual"], np.linalg.norm(system(res["positions"], 0)[1])
    )

    # Losing the second constraint is not a reduction of the same cost.
    def disappearing(x, _):
        j, b = system(x, 0)
        if x[0, 0] > 0.1:
            return j, b * 0
        return sp.vstack([j, j]), np.tile(b, 2)

    stalled = fit_graph(mesh, [[0, 1, 2]], disappearing, [GraphLevel(4, 1, 0.001)])
    assert stalled["history"][-1]["scale"] == 0
    np.testing.assert_array_equal(stalled["positions"], mesh)


test_graph_order_and_acceptance()

# A compact 16-bit mesh index must not wrap when converted to an XYZ column.
large = np.zeros((30001, 3))
row, _ = view_system(
    large, [], [(cams[0], np.array([[30000]], np.uint16), [[1]], [[1.0, 1.0]], 1)]
)
np.testing.assert_array_equal(row.nonzero()[1], [90000, 90001])


def test_withheld():
    # A known non-rigid surface, measured by two perspective cameras. No
    # silhouette, vertex or pixel from the intermediate camera enters fitting.
    i = np.arange(240) + 0.5
    y = 1 - 2 * i / len(i)
    r = np.sqrt(1 - y * y)
    p = np.c_[r * np.cos(i * 2.4), y, r * np.sin(i * 2.4)] * [40, 60, 50]
    faces = ConvexHull(p).simplices.copy()
    flip = np.linalg.det(p[faces]) < 0
    faces[flip] = faces[flip, ::-1]
    x, y, z = p.T
    truth = p.copy()
    truth[:, 2] += 4.0 * np.exp(-((x - 14) ** 2 + y * y) / 750) * (z / 50).clip(0)
    center = [164, 192]
    front = np.array([[2.0, 0, 0, 164], [0, -2.0, 0, 192], [0, 0, 0, 1.0]])

    def cam(yaw, d, dx=0):
        return camera_matrix(front, center, [0.0, yaw, 0.0, 0.0, dx, 0.0, d])

    true_cams = [cam(0, 1 / 440), cam(0.85, 1 / 570)]
    seeds = [cam(0.04, 0.0, -3), cam(0.81, 0.0, 4)]
    anchors = np.flatnonzero((abs(y) > 32) & (z > 5))
    pixels = [project_camera(truth[anchors], c)[0] for c in true_cams]
    fitted, _ = bundle_fit(
        p[anchors], seeds, [center] * 2, pixels, 1, distance=500, pixel_sigma=0.2
    )[-1]
    obs = []
    contours = []
    used = set(anchors)
    for c, t in zip(fitted, true_cams):
        uv = project_camera(truth, t)[0]
        sample = np.flatnonzero((z > 0) & (np.arange(len(p)) % 3 == 0))
        obs.append((c, sample[:, None], np.ones((len(sample), 1)), uv[sample], 1.0))
        hull = ConvexHull(uv).vertices
        used.update(hull)
        used.update(sample)
        ring = uv[hull]
        contours.append((c, (ring + np.roll(ring, 1, axis=0)) / 2, 0.3, None))
    res = fit_graph(
        p,
        faces,
        lambda q, _: view_system(q, faces, obs, contours),
        [GraphLevel(30, 2, 0.05), GraphLevel(12, 0.8, 0.05)],
    )
    q = res["positions"]
    inspect_surface(p, q, faces)
    hold = np.setdiff1d(np.flatnonzero((abs(y) < 32) & (z > 10)), list(used))
    assert len(hold) >= 20
    unseen = cam(0.45, 1 / 490)

    def rms(a, b):
        return np.sqrt(np.mean(np.sum((a - b) ** 2, axis=-1)))

    def score(v):
        return (
            rms(v[hold], truth[hold]),
            rms(
                project_camera(v[hold], unseen)[0],
                project_camera(truth[hold], unseen)[0],
            ),
        )

    before, after = np.array(score(p)), np.array(score(q))
    assert np.all(after < 0.5 * before)
    np.testing.assert_allclose(
        1 / np.linalg.norm(fitted[:, 2, :3], axis=1), [440, 570], rtol=0.02
    )
    print("held-out XYZ and pixels", len(hold), before.round(3), after.round(3))


test_withheld()
