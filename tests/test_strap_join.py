"""A rear binding should find the ribbon even when a cord sits on top."""

import numpy as np
import pytest

from operators.strap_join import edge_pair, shell
from operators.surface_panels import grid


def test_join_selects_ribbon_across_sizes():
    r, f = grid(np.linspace(-0.28, 0.28, 7), np.linspace(-2.0, 0.0, 9))
    ribbon = r[:, [0, 2, 1]]
    p = np.vstack((ribbon, ribbon * [0.1, 1, 1] + [0.2, 0.06, 0]))
    faces = np.vstack((f, f + len(ribbon)))
    start = np.array([[-0.5, 0, 0], [0.5, 0, 0]])
    for scale in (1.0, 0.032, 0.05):
        ids = edge_pair(p * scale, faces, start * scale)
        assert np.all(ids < len(ribbon))
        np.testing.assert_allclose(p[ids, 0], [-0.28, 0.28])
    with pytest.raises(ValueError):
        edge_pair(p, f + len(ribbon), start)
    with pytest.raises(ValueError):
        edge_pair(p, f, np.zeros_like(start))


def test_tab_is_closed_and_keeps_clearance():
    attr, faces = shell()
    front, back = np.split(attr, 2)
    assert np.all(front[:, 2] > back[:, 2])
    np.testing.assert_array_equal(front[:, :2], back[:, :2])
    edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
    assert len(np.unique(edges, axis=0)) == len(edges)
    assert np.all(np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)[1] == 2)
