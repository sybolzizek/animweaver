"""Geometry, scale and attachment invariants for dressed character close-ups."""

import numpy as np
import pytest

from operators.cervical_surface import build
from operators.groom_drape import hang, shoulder_profile, cascade
from operators.fiber_resolve import depth_buffer, resolve
from operators.weave_resolve import SurfaceResponse
from operators.tailored_layers import Bib, harness, identification


def ring(count, h):
    t = np.arange(count) * (2 * np.pi / count)
    return np.column_stack([0.056 * np.cos(t), 0.042 * np.sin(t), np.full(count, h)])


def test_loft_winding_and_limits():
    a = np.vstack([ring(39, -0.002), ring(39, -0.155)])
    b = np.vstack([ring(57, 0.002), ring(57, 0.152), ring(57, 0.041)])

    def loft(u):
        return build(
            a * u,
            b * u,
            np.arange(39)[::-1],
            np.roll(np.arange(57), 13),
            np.arange(114),
            segments=56,
            rows=6,
        )

    r = loft(1.0)
    assert np.allclose(r["points"], loft(17.0)["points"] / 17.0)
    assert np.allclose(r["lower"][39:], a[39:])
    assert np.allclose(r["upper"][57:], b[57:])
    assert np.allclose(r["drive"].sum(1), 1.0)
    assert np.allclose(
        r["drive"][r["top"]], r["high_drive"][np.roll(np.arange(57), 13)]
    )
    tri = r["tri"]
    p, q, s = r["points"][tri].transpose(1, 0, 2)
    normal = np.cross(q - p, s - p)
    assert ((normal[:, :2] * p[:, :2]).sum(1) > 0).all()
    edges = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    assert counts.max() == 2 and (counts == 1).sum() == 96
    with pytest.raises(ValueError):
        build(a, b + 0.3, np.arange(39), np.arange(57), np.arange(114))


def carrier():
    u, d = np.meshgrid(np.arange(140) * (2 * np.pi / 140), np.linspace(0, 6.5, 190))
    return np.column_stack(
        [1.7 * np.cos(u).ravel(), 0.94 * np.sin(u).ravel(), -d.ravel() - 0.85]
    )


def test_split_layers_follow_the_collar():
    profile = shoulder_profile(carrier(), 1.0)
    z = np.linspace(1.0, -0.72, 32)
    root = np.array([0.08 + 0.93 * np.sin(np.linspace(0, 1.7, len(z))), 0 * z, z]).T
    paths = np.repeat(root[None], 34, axis=0)
    paths[::2, :, 0] *= -1
    for layer, direction in [("temple", -1), ("mantle", 1)]:
        m = np.eye(4)
        m[1, 3] = 0.14
        p, r, goal, w = hang(
            paths, np.ones(paths.shape[:2]), m, profile, width=1.0, layer=layer
        )
        assert np.allclose(p[:, 0], paths[:, 0])
        assert np.allclose(w[:, 0], 0)
        assert np.allclose(w[:, -1], 1)
        assert np.allclose(p + m[:3, 3], goal, atol=1.0e-6)
        assert np.all(r[:, -1] < r[:, 0] * 0.09)
        assert np.median(direction * goal[:, -1, 1]) > 0.95
        assert np.std(goal[:, -1, 2]) > 0.05
        assert np.median(goal[:, -1, 2]) < profile[0][-1] - 1.0


def test_cutwork_is_geometry():
    bib = Bib(carrier())
    identification(harness(bib, rows=2))
    p, f, m = bib.merge()
    assert {"silver", "thread", "plate", "tape"}.issubset(set(m))
    assert np.isfinite(p).all() and 0 <= f.min() and f.max() < len(p)
    assert len(f) == len(m)
    for part in ("silver", "plate", "thread"):
        a, b, c = p[f[m == part]].transpose(1, 0, 2)
        assert np.linalg.norm(np.cross(b - a, c - a), axis=1).min() > 1e-12


def test_tucked_locks_preserve_roots():
    profile = shoulder_profile(carrier(), 1.0)
    base = np.linspace([0.02, 0, 1.0], [0.91, 0, -0.66], 40)
    p = np.repeat(base[None], 100, axis=0)
    p[:50, :, 0] *= -1
    _, r, goal, _ = hang(
        p, np.ones(p.shape[:2]), np.eye(4), profile, width=1, layer="temple"
    )
    q, radius = cascade(goal, r, profile, unit=0.1, width=1, tuck=-1)
    assert np.allclose(q[:, 0], p[:, 0])
    assert np.all(radius >= 0)
    assert (q[:50, -1, 1] > 0).sum() > 10
    assert (q[50:, -1, 1] < 0).all()
    assert np.isfinite(q).all()


def test_fabric_contact_occlusion_and_view_exit():
    sizes = (40, 40)
    camera = np.array([35.0, -35.0, 20.0, 20.0])
    tri = np.array([[0, 1, 2], [0, 2, 3]])
    p = np.array(
        [[-0.45, -0.45, -1], [0.45, -0.45, -1], [0.45, 0.45, -1], [-0.45, 0.45, -1]],
        "f",
    )
    chart = dict(p=p, tri=tri, slot=np.array([0, 0]), materials=np.array(["rib"]))
    faces = np.vstack([tri, 4 + np.array([[0, 1, 3], [1, 2, 3]])])
    hit = SurfaceResponse(chart, faces, cloth=["rib"], webbing=["rib"])
    surface = np.vstack([p * 0.3 + [0.12, 0, 0], p]).astype("f")
    depth_buffer(surface, faces, camera, sizes, hit=hit)
    assert np.any(hit.change)
    assert hit.change[20, 31] == 0
    depth_buffer(surface + [3, 0, 0], faces, camera, sizes, hit=hit)
    assert not hit.change.any()
    with pytest.raises(ValueError):
        SurfaceResponse(
            dict(chart, slot=np.array([1, 0])), faces, cloth=["rib"], webbing=[]
        )


def test_fringe_stays_on_projected_samples():
    base = np.full((15, 32, 3), 24, "f")
    signal = np.zeros_like(base)
    signal[1:10, 11:13] = [0.019, 0.01, 0.007]
    image = resolve(base, signal, fringe=0.8)
    mask = signal[:, :, 0] > 0
    assert np.array_equal(image[~mask], base[~mask])
    assert not np.array_equal(image[mask], base[mask])
