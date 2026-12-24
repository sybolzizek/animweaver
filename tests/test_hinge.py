from pathlib import Path
import sys, numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.pattern_cut import split_courses, articulation
from operators.dressing import hinged_support, span_history
from operators.tailoring import Pattern


def test_hinge():
    P = Pattern()
    v, u = np.indices((9, 5))
    a = np.stack((u, v), -1) * 0.01
    b = articulation(a, 2, 6, 0.02, [0, 0.5, 1, 0.5, 0])
    assert np.isclose(b[6, 2, 1], 0.08) and np.array_equal(a[:, 0], b[:, 0])
    p = np.dstack((a, np.zeros_like(u)))
    P.panel("test", b, p)
    Q, _, idx = split_courses(P, {"test": dict(w=u, uv=a, mat=0)}, {"test": [2, 6]})
    q, f, w = Q.join(Q.arrays()[1])
    assert np.allclose(q[w[idx]], p.reshape(-1, 3)) and len(f) == 32
    with np.testing.assert_raises(ValueError):
        split_courses(P, {}, dict(test=[5, 3]))
    assert np.allclose(hinged_support(p, [0, 0, 0], 1, (0.1, 0.2)), p)
    assert np.allclose(span_history(q[None], [w[idx[:5]]])["excess"], 0)


if __name__ == "__main__":
    test_hinge()
    print("hinge ok")
