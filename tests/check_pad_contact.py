"""Deterministic moving-target wrist and pad regressions, without Blender."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.pad_contact import solve


def test_plane():
    # Wrist on the origin. Four finger paths have different lengths and a
    # slight initial curl. The thumb is deliberately shorter than the rest.
    w = np.zeros(3)
    hand = np.zeros((5, 4, 3))
    hand[:, :, 0] = [0.087, 0.122, 0.147, 0.166]
    hand[:, :, 1] = np.arange(2, -3, -1)[:, None] * 0.018
    hand[:, :, 2] = [0, -0.004, -0.015, -0.027]
    hand[0, :, 0] *= 0.68
    hand[-1, :, 0] *= 0.89
    pads = hand[:, 3] + [0, 0, -0.005]

    def clearance(point):
        return np.array([0.0, 0.0, 1.0]), point[2] + 0.049

    axes, pivots, q, gaps = solve(w, hand, pads, clearance)
    assert len(gaps) == 4 and max(abs(x) for x in gaps.values()) < 0.002
    assert np.isfinite(axes).all() and np.isfinite(pivots).all()
    assert np.max(abs(q)) < np.radians(26)
    shift = np.array([0.45, 0.54, 0.34])
    _, _, q2, gaps2 = solve(
        w + shift, hand + shift, pads + shift, lambda v: clearance(v - shift)
    )
    np.testing.assert_allclose(q, q2, atol=1.0e-6)
    assert gaps.keys() == gaps2.keys()
    # No mesh samples must be a pass-through.
    _, _, idle, missing = solve(w, hand, pads[:0], clearance)
    assert not idle.any() and not missing


if __name__ == "__main__":
    test_plane()
    print("Pad contact OK")
