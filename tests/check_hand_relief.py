"""Regression for hand chart sidedness, scale and anatomical anchoring."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.hand_relief import chart, fields


def test_projection():
    wrist = np.array([0.25, 0.5, 0.9])
    q = (
        np.array(
            [
                [-0.034, 0.101, 0],
                [-0.011, 0.102, 0],
                [0.011, 0.098, 0],
                [0.031, 0.091, 0.003],
            ]
        )
        + wrist
    )
    pts = np.array([[0.0, 0.05, -0.01], [0, 0.05, 0.02], [0.03, 0.2, -0.003]]) + wrist
    ns = np.array([[0, 0, -1], [0, 0, 1], [0, 0, -1]])
    uv, mask, marks, L = chart(pts, ns, wrist, q, True)
    np.testing.assert_allclose(mask, [1, 0, 0])
    mx = np.diag([-1, 1, 1])
    uv1, m1, q1, L1 = chart(3 * pts @ mx, ns @ mx, 3 * wrist @ mx, 3 * q @ mx, False)
    for a, b in ((uv, uv1), (mask, m1), (marks, q1), (3 * L, L1)):
        np.testing.assert_allclose(a, b, atol=1e-10)
    u, v = np.meshgrid(np.linspace(-0.55, 0.55, 250), np.linspace(-0.35, 1.40, 400))
    broad, ridge, vein = fields(u, v, marks)
    assert 0.015 < broad.max() < 0.025
    assert 0.8 < ridge.max() < 1.2
    assert 0.9 < vein.max() <= 1.0
    assert not vein[v > 0.9].any()
    assert not ridge[v > 1.25].any()
    i = np.argmin(abs(v[:, 0] - 0.77))
    peaks = (
        np.where((ridge[i, 1:-1] > ridge[i, :-2]) & (ridge[i, 1:-1] > ridge[i, 2:]))[0]
        + 1
    )
    assert len(peaks) == 4
    np.testing.assert_allclose(
        u[i, peaks], marks[:, 0] * (0.46 + 0.54 * 0.77 / marks[:, 1]), atol=0.003
    )


if __name__ == "__main__":
    test_projection()
    print("Hand projection and dorsal fields OK")
