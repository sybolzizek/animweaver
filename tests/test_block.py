from pathlib import Path
import numpy as np, sys
from xml.etree import ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.pattern_cut import draft_block, layout_svg
from operators.tailoring import Pattern


def test_block():
    p = Pattern()
    q = draft_block(
        [(0, 0, -50, 50), (8, 200, -70, 70)], (9, 7), crown=(4, np.arange(7) * 2)
    )
    assert np.isclose(q[-1, -1, 1], 0.212)
    p.panel("test & sample", q, np.dstack([q, np.zeros(q.shape[:2])]))
    ElementTree.fromstring(layout_svg(p))
    with np.testing.assert_raises(ValueError):
        draft_block([(0, 0, -50, 50), (8, -200, -70, 70)], (9, 7))


if __name__ == "__main__":
    test_block()
    print("block ok")
