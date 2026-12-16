"""Adaptive material nets, area accounting, hidden seams and locked motion."""

from dataclasses import replace
import numpy as np
from operators.surface_edit import build_section_network, observe, refine_curve_sections
from operators.surface_edit.relief import Relief
from check_depth_fusion import plane, fixture


def test_network():
    p, f = plane()
    cam = fixture()[0]["views"][0].camera
    shape = (161, 161)
    mask = np.ones(shape, bool)
    mask[:, 78:82] = False
    hits = observe(p, f, cam, shape, visible=mask)
    confidence = np.where(p[:, 0] > 0.02, 0.95, 0.25)
    z = 0.025 * np.cos(7 * p[:, 0]) + 0.008 * np.sin(22 * p[:, 1])
    normal = np.broadcast_to([0.0, 0.0, -1.0], p.shape)
    field = Relief(hits.topology, hits.geometry, -z, normal, confidence, {}, (cam,))
    net = build_section_network(p, f, hits, field)
    s = net.sections
    assert np.all(np.bincount(net.node_index) == 2)
    assert set(net.direction) == {0, 1}
    assert (net.spacing[net.xy[:, 0] > 92] == 4).any()
    assert np.all(net.spacing[net.xy[:, 0] < 68] == 16)
    uniform = build_section_network(p, f, hits, field, spacing=4, levels=0)
    assert len(net.xy) < len(uniform.xy)
    assert net.report["uniform_nodes"] == len(uniform.xy)
    assert sum(net.report["spacing_px"].values()) == len(net.xy)
    assert net.report["support_fraction"] == 1.0
    staged = build_section_network(p, f, hits, field, refine_confidence=(0.15, 0.75))
    assert 8 in staged.report["spacing_px"] and 4 in staged.report["spacing_px"]
    assert 0 < staged.report["finest_fraction"] < 1
    # Both families must bind exactly the same 3D material sample.
    indices = [np.flatnonzero(net.direction[s.station] == i) for i in (0, 1)]
    a, b = [v[np.argsort(net.node_index[v])] for v in indices]
    assert (s.rows[a] - s.rows[b]).nnz == 0
    np.testing.assert_allclose(s.area[a], s.area[b])
    interior = np.all((net.xy >= [100, 48]) & (net.xy <= [120, 112]), axis=1)
    assert interior.any()
    np.testing.assert_allclose(s.area[a][interior], 8 / 120**2)
    assert s.area.sum() <= len(hits.xy) / 120**2
    for i in range(len(s.frames)):
        u = net.xy[net.node_index[s.station == i], 0]
        assert (u < 78).all() or (u > 81).all()
    # Exactly affine data is reproduced in both orientations.
    np.testing.assert_allclose(s.rows.sum(1), 1.0)
    xyz = s.rows @ p
    world = np.einsum("nij,nj->ni", s.frames[s.station], s.local_delta)
    assert np.max(np.abs(world[:, :2])) < 1.0e-10
    np.testing.assert_allclose(xyz[:, 0] * 120 + 80, net.xy[net.node_index, 0])
    flat = replace(field, weight=np.ones(len(p)), offset=np.full(len(p), -0.02))
    full = build_section_network(p, f, hits, flat)
    np.testing.assert_allclose(
        full.sections.profile(0.06), full.sections.local_delta, atol=1.0e-10
    )
    q = refine_curve_sections(
        p,
        f,
        full.sections,
        [0.05, 0.025],
        falloff=0.12,
        limit=0.04,
        normal_only=True,
        iterations=2,
        pins=[312],
    )["positions"]
    np.testing.assert_array_equal(q[:, :2], p[:, :2])
    np.testing.assert_array_equal(q[312], p[312])
    assert np.median(q[:, 2]) > 0.015
    for kw in (
        dict(spacing=13),
        dict(levels=-1),
        dict(region=0),
        dict(refine_confidence=1.2),
        dict(refine_confidence=(0.1,)),
        dict(refine_confidence=(0.1, np.nan)),
    ):
        with np.testing.assert_raises(ValueError):
            build_section_network(p, f, hits, field, **kw)
    with np.testing.assert_raises(ValueError):
        build_section_network(p + 0.001, f, hits, field)
    print("adaptive nodes", len(net.xy), "uniform nodes", len(uniform.xy))


if __name__ == "__main__":
    test_network()
