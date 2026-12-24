from pathlib import Path
import numpy as np, sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.inverse_cut import (
    develop,
    respace_notches,
    validate_spacing,
    balance_seam,
)


def test_cut():
    x, y = np.meshgrid(np.linspace(0, 0.2, 15), np.linspace(0, 0.35, 20))
    p = np.stack([x, y, 0 * x], -1)
    q = develop(p)
    w = p.copy()
    w[..., 0] *= 1.1
    r = develop(p, previous=(q, w), feedback=0.5)
    assert np.ptp(r[..., 0]) < np.ptp(q[..., 0])
    a = balance_seam(r, "bottom", q[-1], rows=8, extra=0.003)
    assert np.isclose(np.linalg.norm(np.diff(a[-1], axis=0), axis=1).sum(), 0.203)
    damaged = p.copy()
    damaged[:, -1, 0] += 0.1
    with np.testing.assert_raises(ValueError):
        validate_spacing(damaged, 3)
    validate_spacing(np.stack([respace_notches(v, 15) for v in damaged]), 2)
    np.testing.assert_allclose(respace_notches(p[0], 9, marks=[(7, 3)])[3], p[0, 7])


if __name__ == "__main__":
    test_cut()
    print("inverse response ok")
