import unittest
import tempfile
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators"))
from surface_edit.portrait_loop import run_files, pixel_warp


class Loop(unittest.TestCase):
    def test_branch(self):
        p = np.zeros((478, 2))
        p[468, 0] = -15
        p[473, 0] = 15
        p[152, 1] = 50

        def face(v):
            a = p.copy()
            a[291, 0] = v
            return a

        parents = []

        def render(parent, d, c):
            parents.append(parent.name if parent else None)
            return [
                dict(enumerate([face(15), face(30), None, face(11)]))[int(d.name)]
            ] * 2

        with tempfile.TemporaryDirectory() as tmp:
            best = run_files(Path(tmp) / "job", [face(10)] * 2, lambda a: a, render)
            self.assertEqual(parents, [None, "0", "0", "0"])
            self.assertEqual(best.name, "3")

    def test_batch(self):
        a = pixel_warp([[0, 0], [0, 0]], [[0, 0, 2, 3, 1]] * 2, batch=1)
        np.testing.assert_allclose(a, [[2, 3], [2, 3]])
