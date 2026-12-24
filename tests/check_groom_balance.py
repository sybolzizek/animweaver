"""Scalp pitch bounds, guide lengths and interval checks for the forelock pass."""

from pathlib import Path
import sys
import numpy as np
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.groom_balance import advance, travel


class Sphere:
    def rebind(self, paths, *, fade, clearance):
        x = paths.copy()
        n = x[:, 0] / np.linalg.norm(x[:, 0], axis=-1, keepdims=True)
        x[:, 0] = n * (1 + clearance)
        return x, n


def test_pitch():
    cap = SimpleNamespace(
        center=np.zeros(3), radii=np.ones(3), unit=1, surface=Sphere()
    )
    p = np.array(
        [
            [[0, -0.8, 0.6], [0.3, -0.76, 0.9], [0.73, -0.12, 0.81], [1.0, 1.0, -1.8]],
            [[0, 0.96, 0.28], [0, 1.3, 0.3], [0, 1.7, -0.5], [0.8, 1.6, -1.7]],
        ]
    )
    q = advance(p, cap, 0.11)
    assert q[0, 0, 2] < p[0, 0, 2] - 0.06
    assert q[0, 1, 1] < p[0, 1, 1] - 0.075
    np.testing.assert_allclose(np.linalg.norm(q[0, 0]), 0.997)
    np.testing.assert_array_equal(p[1], q[1])
    np.testing.assert_array_equal(p[:, -1], q[:, -1])


def test_sweep():
    f = np.linspace(0.0, 1.0, 34)
    p = np.stack(
        [np.stack((0.14 * f * side, -0.04 * f, -f * 0.37), axis=1) for side in (-1, 1)]
    )
    frames, d = travel(p, [-1, 1], [(1, 7, 0.84), (11, 22, -0.65)])
    assert frames[0] == 0 and frames[-1] == 23 and frames == sorted(set(frames))
    np.testing.assert_array_equal(d[:, :, 0], 0.0)
    np.testing.assert_array_equal(d[[0, -1]], 0.0)
    lengths = np.linalg.norm(np.diff(p, axis=1), axis=-1)
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(p + d, axis=2), axis=-1),
        np.broadcast_to(lengths, d.shape[:2] + (p.shape[1] - 1,)),
        atol=1.0e-7,
    )
    assert d[frames.index(2), 0, -1, 0] > 0.08
    assert d[frames.index(12), 1, -1, 0] < -0.08
    for bad in [
        [(1, 1, 0)],
        [(2, 6, 0.5), (4, 7, 1.0)],
        [(1, 2, 0.3), (3, 4, float("nan"))],
        [(3, 4, 2.0)],
    ]:
        try:
            travel(p, [-1, 1], bad)
        except ValueError:
            continue
        raise AssertionError("Invalid interval accepted")


if __name__ == "__main__":
    test_pitch()
    test_sweep()
    print("Groom balance OK")
