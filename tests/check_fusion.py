"""Real triangulated fixture with synthetic camera evidence and renderer."""

import numpy as np
from scipy import sparse as sp
from operators.surface_edit import (
    fit_evidence,
    Evidence,
    GraphLevel,
    inspect_surface,
    observe,
    RegisteredView,
    fit_registered_views,
    fiber_field,
    trace_fibers,
    choose_render,
)
from operators.surface_edit.graph import _graph
from operators.surface_edit.graph_fit import _guard
from check_depth_fusion import plane


def test_units():
    p, f = plane()
    J = sp.eye(p.size, format="csr")
    x = J[0::3]
    y = J[1::3]

    def solve(scale):
        blocks = {
            "x": Evidence(x, np.full(len(p), 0.02)),
            "y": Evidence(y * scale, np.full(len(p), -0.04 * scale)),
        }
        return fit_evidence(
            p,
            f,
            blocks,
            [GraphLevel(0.27, 0.01, 0.001, 2), GraphLevel(0.14, 0.01, 0.001, 2)],
        )

    a = solve(1)
    b = solve(1800)
    np.testing.assert_allclose(a["positions"], b["positions"], atol=1.0e-8)
    for item in a["balance"]:
        assert (
            max(item["effective_gradient"]) / min(item["effective_gradient"]) < 1.0001
        )
        assert np.all(np.array(item["accepted"]) < np.array(item["initial"]))
    assert np.linalg.norm(a["positions"] - p) > 0.1
    conflict = fit_evidence(
        p,
        f,
        dict(
            one=Evidence(x, np.full(len(p), 0.02)),
            two=Evidence(x, np.full(len(p), -0.08)),
        ),
        [GraphLevel(0.2, 0.02, 0.01, 1)],
    )
    np.testing.assert_allclose(conflict["positions"], p, atol=1.0e-7)
    assert conflict["balance"][0]["cosine"][0][1] < -0.999


def test_image():
    p, f = plane()
    y, x = np.indices((128, 128))
    v = np.uint8(120 + 48 * np.sin(0.29 * x) + 28 * np.sin(0.16 * y + 0.08 * x))
    t = np.roll(v, 2, axis=1)
    m = np.array([[110.0, 0, 0, 64], [0, 110, 0, 64], [0, 0, 0, 1]])
    h = observe(p, f, m, v.shape)
    masks = {"outer": abs(x - 64) < 38, "inner": abs(x - 64) < 20}
    view = RegisteredView(
        h, v, t, 1.0, masks, ((x > 60).astype(int), (x > 62).astype(int), [[1]])
    )

    def run(renderer):
        return fit_registered_views(
            p, f, {"a": view}, [GraphLevel(0.2, 0.02, 0.01, 2)], renderer
        )

    def render(q):
        delta = np.mean(q[:, 0] - p[:, 0])
        return {"a": np.roll(v, round(110 * delta), axis=1)}

    good = run(render)
    assert good["selected"] == "stage0"
    assert good["selection"]["stage0"]["gain"] > 0.05
    bad = run(lambda q: {"a": 255 - v})
    assert bad["selected"] == "rest"
    np.testing.assert_array_equal(bad["positions"], p)
    chosen, trace = choose_render(
        {
            "a": {"front": {"tiny": 1, "face": 2}},
            "b": {"front": {"tiny": 1.2, "face": 0.1}},
        }
    )
    assert chosen == "a" and trace["b"]["regressions"]
    with np.testing.assert_raises(ValueError):
        run(lambda q: {})


def test_local():
    # A frozen strip at the stretch limit must not suppress a distant valid motion.
    n = 220
    a = np.arange(n - 1)
    p = np.array([[float(x), float(y), 0] for y in range(2) for x in range(n)])
    f = np.vstack((np.c_[a, a + n, a + 1], np.c_[a + n, a + 1, a + n + 1]))
    _, _, e, g = _graph(p, f)
    q = p.copy()
    q[:, 0] += 0.7999999 * np.maximum(0, p[:, 0] - n * 0.1)
    r = q.copy()
    r[:, 0] += 0.05 * np.clip(p[:, 0] - n * 0.25, 0.0, 1.0)
    r[:, 2] += 0.15 * np.maximum(0, 1 - p[:, 0] / (n * 0.08))
    legacy, _ = _guard(p, f, e, g + g.T, q, r, isolate=False)
    trial, _ = _guard(p, f, e, g + g.T, q, r, isolate=True)
    assert np.max(legacy[:, 2]) < 1e-5
    # Only the six-edge transition band may be attenuated.
    free = p[:, 0] <= n * 0.1 - 6
    np.testing.assert_allclose(trial[free, 2], r[free, 2])
    assert np.linalg.norm(trial[:, 2]) > 0.999 * np.linalg.norm(r[:, 2])
    assert inspect_surface(p, trial, f)["within_bounds"]


def test_fibers():
    y, x = np.indices((90, 90))
    field = fiber_field(100 + np.sin((x - y) * 0.8) * 50)
    for count in [7, 8]:
        path = trace_fibers(field, [[41.0, 42.0]], [[1.0, 1.0]], [15.0], count)
        np.testing.assert_allclose(
            np.linalg.norm(np.diff(path, axis=1), axis=2), 15 / (count - 1), atol=0.0001
        )
        assert abs(path[0, -1, 0] - path[0, -1, 1] + 1) < 0.01


if __name__ == "__main__":
    test_units()
    test_image()
    test_local()
    test_fibers()
    print("fusion checks passed")
