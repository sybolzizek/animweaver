"""Synthetic profile, surface and expression invariants. Does not need Blender or FLAME."""

import numpy as np
import pytest

from operators.portrait_performance import (
    binocular,
    camera_arc,
    acting_schedule,
    orientation,
)
from operators.portrait_arc_fit import local_barrier
from operators.jaw_envelope import fair_transition


def test_socket_fairing_preserves_actor_and_weld():
    pytest.importorskip("scipy")
    yy, xx = np.mgrid[-4:5, -4:5]
    zz = (yy == 0) * .18
    p = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    grid = np.arange(len(p)).reshape(xx.shape)
    a = grid[:-1, :-1].ravel()
    tri = np.vstack((np.c_[a,a+1,a+9], np.c_[a+1,a+10,a+9]))
    edges = np.unique(np.sort(tri[:, [[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    field = np.clip(.5+yy.ravel()/4, 0., 1.)
    pinned = xx.ravel()==0
    def offset(k):
        return fair_transition(p*k, tri, edges, field, fixed=pinned,
                               radius=1.6*k, limit=.06*k)
    d=offset(1.)
    assert 0 < np.linalg.norm(d,axis=1).max() <= .06+1.e-12
    assert (d[(xx.ravel()==0) | (abs(xx.ravel())==4) | (abs(yy.ravel())>=2)]==0).all()
    assert np.all(orientation(p, p+d, tri)>=.55)
    np.testing.assert_allclose(offset(.001), d*.001, atol=1.e-12)
    assert np.array_equal(pinned, xx.ravel()==0)
    with pytest.raises(ValueError):
        fair_transition(p, tri, edges, field[:-1], fixed=pinned, radius=1., limit=.1)


def test_partial_blink_preserves_noninteger_event_order():
    keys = [
        (1.0, dict(focus=-0.3)),
        (2.0, dict(focus=0.6, lid=0.4)),
        (3.0, dict(lid=-0.21, corner=0.9)),
    ]
    shots = acting_schedule(keys, [0.0, 1.5, 2.0, 2.25, 3.1])
    assert shots[0][1]["focus"] == pytest.approx(-0.3)
    assert shots[1][1]["focus"] == pytest.approx(0.15)
    assert shots[2][1]["lid"] == pytest.approx(0.4)
    assert shots[3][1]["corner"] == pytest.approx(0.9 * 0.15625)
    assert shots[-1][1]["lid"] == pytest.approx(-0.21)
    assert shots[-1][1]["focus"] == 0.0
    with pytest.raises(ValueError):
        acting_schedule(keys[::-1], [1])
    with pytest.raises(ValueError):
        acting_schedule([(1.0, dict(lidd=0.4)), (2.0, {})], [1])
    with pytest.raises(ValueError):
        acting_schedule(keys[:1], [1])


def test_projected_area_fix_preserves_distant_animation():
    p = np.array(
        [[0, 0, 0], [0.015, 0, 0], [0, 1, 0], [1, 0, 0], [2, 0, 0], [2, 1, 0]], float
    )
    d = np.zeros_like(p)
    d[1, 0] = -0.03
    d[3:, 2] = 0.7
    faces = np.arange(6).reshape(2, 3)
    q, n = local_barrier(p, d, faces)
    assert n > 0
    assert orientation(p, p + q, faces).min() >= 0.24
    np.testing.assert_array_equal(q[3:], d[3:])
    stable, n = local_barrier(p, q, faces)
    assert n == 0
    np.testing.assert_array_equal(q, stable)
    np.testing.assert_array_equal(d[0], 0)


def test_registration_ignores_unselected_skin():
    p = np.array(
        [
            [-0.51, -1.0, 2.0],
            [-0.49, -1.0, 2.0],
            [0.51, -1.0, 2.0],
            [0.49, -1.0, 2.0],
            [22.0, 13.0, 44.0],
        ]
    )
    center, span = binocular(p, slice(None, 4))
    np.testing.assert_allclose(center, [0, -1.0, 2.0])
    assert span == pytest.approx(1.0)
    with pytest.raises(ValueError):
        binocular(abs(p), slice(None, 4))


def test_camera_recalibration_is_invariant_to_roll_translation_and_scale():
    chain = [
        234,
        93,
        132,
        58,
        172,
        136,
        150,
        149,
        176,
        148,
        152,
        377,
        400,
        378,
        379,
        365,
        397,
        288,
        361,
        323,
        454,
    ]
    lm = np.zeros((478, 2))
    lm[[468, 473]] = [[-40.0, 0], [40.0, 0]]
    t = np.linspace(-1.5, 1.5, len(chain))
    lm[chain] = np.c_[np.sin(t) * 72, np.cos(t) * 135]
    arc = camera_arc(lm)(t)
    np.testing.assert_allclose(arc, arc[::-1])
    assert arc[10] == pytest.approx(135 / 80)
    q = lm @ [[0.8, -0.6], [0.6, 0.8]] * 1.65 + [103.0, 240.0]
    np.testing.assert_allclose(camera_arc(q)(t), arc)
    lm[chain] = lm[chain[::-1]]
    with pytest.raises(ValueError):
        camera_arc(lm)


@pytest.mark.parametrize("fraction", [0, 1, 1.02])
def test_reject_invalid_projection_floor(fraction):
    p = np.eye(3)
    with pytest.raises(ValueError):
        local_barrier(p, p, [[0, 1, 2]], fraction=fraction)


def test_degenerate_registration_cannot_be_accepted_silently():
    with pytest.raises(ValueError):
        local_barrier(np.ones((3, 3)), np.eye(3), [[0, 1, 2]])
    with pytest.raises(ValueError):
        local_barrier(np.eye(3), np.eye(3) * np.nan, [[0, 1, 2]])
    with pytest.raises(ValueError):
        local_barrier(np.eye(3), np.eye(3), [[0, 1, -1]])
