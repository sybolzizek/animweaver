"""Regression for depth visibility, UV ownership and constrained normal fitting."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators import reference_shape as rs, reference_bake as rb
from operators.reference_volume import View, normals


def main():
    y, x = np.mgrid[-0.1:0.1:9j, -0.1:0.1:9j]
    p = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    f = []
    for i in range(8):
        for j in range(8):
            k = i * 9 + j
            f.extend([(k, k + 1, k + 10), (k, k + 10, k + 9)])
    f = np.asarray(f)
    mask = np.zeros((100, 100), bool)
    mask[8:92, 8:92] = True
    v = View(mask, np.array([[400.0, 0, 0, 50], [0, -400.0, 0, 50]]))
    uv = (p[:, :2] + 0.1) / 0.2
    fields = np.zeros((100, 100, 6))
    fields[:] = [0.28, 0.13, 0.07, 0.57, 0.5, 1.0]
    # An occluding sheet is nearer in world depth.
    stacked = np.vstack([p, p + [0, 0, 0.025]])
    fs = np.vstack([f, f + len(p)])
    n = normals(stacked, fs)
    w = rs.visibility(stacked, n, v, rs.zbuffer(stacked, fs, v))
    assert np.count_nonzero(w[: len(p)]) == 0
    assert w[len(p) :].mean() > 0.95
    charts = np.concatenate([uv[f] * [0.47, 0.95], uv[f] * [0.47, 0.95] + [0.52, 0]])
    tex, sup, report = rb.bake(
        stacked, fs, charts, [(v, fields, 1)], size=192, tolerance=0.004
    )
    assert report["fraction"] < 0.56 and report["fraction"] > 0.42
    assert sup[:, :90].max() == 0 and sup[:, 110:].max() > 0.9
    # Tilted measured normals on a flat carrier require actual geometry change.
    camera_normals = np.zeros((100, 100, 3))
    camera_normals[:] = [-0.1, 0, -np.sqrt(0.99)]
    image_depth = np.ones((100, 100))
    confidence = mask.astype(float)
    ob = rs.Observation(v, image_depth, camera_normals, confidence)
    q, report = rs.fit(p, f, [ob], limit=0.006)
    assert report["views"][0]["normal_support"] > 40
    assert 0.0001 < np.max(abs(q[:, 2] - p[:, 2])) < 0.00601
    flat = rb.bake_normals(p, f, uv[f], [ob], size=128)
    assert np.isfinite(flat).all()
    assert flat[..., 2].min() > 0.95
    assert (flat[..., 0] < 0.49).any()
    test_rgb = np.full((100, 100, 3), [65, 40, 30], dtype=np.uint8)
    test_rgb[42:58, 42:58] = [220, 215, 210]
    prior = rb.material_fields(
        test_rgb, mask, camera_normals, confidence, tone=[0.2, 0.13, 0.1]
    )
    assert np.max(prior[43:57, 43:57, 0]) < 0.29
    print("PASS")


if __name__ == "__main__":
    main()
