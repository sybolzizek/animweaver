from pathlib import Path
import sys, numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.reference_shape import (
    transfer_support,
    segment_clearance,
    fit,
    Observation,
)
from operators.reference_volume import View, support_envelope


def test_support():
    x, y = np.meshgrid(np.linspace(-0.1, 0.1, 12), np.linspace(-0.1, 0.1, 12))
    p = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    f = np.vstack([i[:, None] + [0, 1, 12], i[:, None] + [1, 13, 12]])
    a = p.copy()
    a[64, 2] = 0.002
    q = transfer_support(p, a, f, radius=0.03)
    assert 0 < q[64, 2] < 0.001
    assert np.allclose(
        segment_clearance([[1.0, 0, 0]], [[[0, 0, 0], [0, 0, 1]]], [0.2]), 0.8
    )
    u = np.linspace(-0.1, 0.1, 33)
    t = np.linspace(0, np.pi * 2, 32, endpoint=False)
    u, t = np.meshgrid(u, t)
    v = np.stack([u, 0.04 * np.cos(t), 0.03 * np.sin(t)], -1).reshape(-1, 3)
    s, tri, _, _ = support_envelope(v, v * 0.7, spacing=0.005, directions=24)
    assert len(tri) > 0 and np.isfinite(s).all()
    mask = np.zeros((101, 101), bool)
    mask[8:93, 8:93] = True
    obs = Observation(
        View(mask, [[400, 0, 0, 50], [0, -400, 0, 50]]),
        np.zeros_like(mask, float),
        np.zeros((*mask.shape, 3)),
        np.ones(mask.shape),
    )
    m = np.column_stack((p[:, 0], p[:, 1], 0.12 - 10.0 * (p[:, 0] ** 2 + p[:, 1] ** 2)))
    _, report = fit(m, f, [obs], silhouette=1.0)
    assert report["views"][0]["contour"] > 0


if __name__ == "__main__":
    test_support()
    print("support ok")

