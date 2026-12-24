"""Fit open contact boundaries, distribute sewing ease, dress under gravity."""

import numpy as np
from .sewn_motion import solve, weld_cache
from .pattern_cut import relax_sewn
from .inverse_cut import inspect_seams


def register_opening(points, target, *, axis=2):
    """Align transverse bounding centres without changing support height."""
    a, b = (np.asarray(v, float) for v in (points, target))
    if any(
        v.ndim != 2 or v.shape[1] != 3 or len(v) < 3 or not np.isfinite(v).all()
        for v in (a, b)
    ):
        raise ValueError("two sampled cross sections required")
    delta = (b.min(0) + b.max(0) - a.min(0) - a.max(0)) * 0.5
    delta[axis] = 0
    return delta


def open_rim(center, outer, inner, depth, count=48):
    """Open elliptical collision band, with inward bore, upper lip and outer wall."""
    if (
        count < 8
        or depth <= 0
        or not np.all(np.asarray(outer) > inner)
        or min(inner) <= 0
    ):
        raise ValueError("invalid rim")
    theta = np.arange(count) * 2 * np.pi / count
    unit = np.column_stack((np.cos(theta), np.sin(theta)))
    p = (
        np.vstack(
            [
                np.column_stack((unit * r, np.full(count, z)))
                for r, z in [(outer, -depth), (outer, 0), (inner, 0), (inner, -depth)]
            ]
        )
        + center
    )
    i = np.arange(3 * count)
    j = i + 1 - (i % count == count - 1) * count
    return p, np.stack([i, j, j + count, i + count], 1)


def edge_ease(flat, partner, *, extra, distribution, rows):
    """Introduce measured excess length on the last row, tapering into the cut."""
    a = np.array(flat, float, copy=True)
    w = np.asarray(distribution, float)
    if (
        a.ndim != 3
        or a.shape[-1] != 2
        or not 1 <= rows < len(a)
        or w.shape != (a.shape[1] - 1,)
        or np.any(w < 0)
        or not np.isfinite(w).all()
        or w.sum() <= 0
    ):
        raise ValueError("invalid edge weights")
    diff = np.diff(a[-1], axis=0)
    lengths = np.linalg.norm(diff, axis=1)
    wanted = np.linalg.norm(np.diff(partner, axis=0), axis=1).sum() + extra
    if np.any(lengths <= 0) or wanted <= 0:
        raise ValueError("invalid seam")
    change = (wanted - lengths.sum()) * w / w.sum()
    if np.any(lengths + change <= 0):
        raise ValueError("seam reversal")
    offset = np.vstack(
        ([0.0, 0.0], np.cumsum(diff * (change / lengths)[:, None], axis=0))
    )
    u = np.linspace(0, 1, rows + 1)[1:, None, None]
    a[-rows:] += (offset - offset.mean(0)) * u * u * (3 - 2 * u)
    return a


def dress(
    pattern, weights, colliders, displacements, *, ramp, frames, limit=None, **settings
):
    """Drive supports, then let unpinned cloth settle. Distances in metres."""
    free, seams = inspect_seams(pattern)
    p = pattern.arrays()[1]
    d = np.asarray(displacements, float)
    if d.shape != p.shape or not 1 <= ramp < frames or not np.isfinite(d).all():
        raise ValueError("invalid fitting trajectory")
    t = np.minimum(np.arange(frames) / ramp, 1)[:, None, None]
    guides = p + t * t * (3 - 2 * t) * d
    raw, faces, index = solve(pattern, guides, weights, colliders, **settings)
    points = (
        raw
        if limit is None
        else relax_sewn(raw, weld_cache(pattern, guides)[0], faces, limit=limit)
    )
    return dict(
        raw=raw, points=points, faces=faces, index=index, free=free, seams=seams
    )


def moving_form(name, positions, triangles):
    """Blender collision proxy from a world-space mesh cache. Add to collision_set afterwards."""
    import bpy
    from .guided_cloth import capture

    p = np.asarray(positions, float)
    f = np.asarray(triangles)
    if (
        p.ndim != 3
        or len(p) < 2
        or p.shape[2] != 3
        or not np.isfinite(p).all()
        or f.ndim != 2
        or f.shape[1] != 3
        or f.dtype.kind not in "iu"
        or f.min() < 0
        or f.max() >= p.shape[1]
    ):
        raise ValueError("Expected sampled points and triangle indices")
    me = bpy.data.meshes.new(name)
    me.from_pydata(p[0].tolist(), [], f.tolist())
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.hide_render = True
    capture(ob, p, bpy.context.scene.frame_start)
    return ob


def under_layer(points, directions, cover, faces, *, gap, reach):
    """One-way lining clearance along supplied outward rays, bounded in world units."""
    from mathutils.bvhtree import BVHTree

    p = np.asarray(points, float)
    d = np.broadcast_to(directions, p.shape)
    if not 0 <= gap < reach or not np.isfinite(p).all() or not np.isfinite(d).all():
        raise ValueError("invalid clearance")
    tree = BVHTree.FromPolygons(np.asarray(cover).tolist(), np.asarray(faces).tolist())
    out = p.copy()
    for i, (v, u) in enumerate(zip(p, d)):
        size = np.linalg.norm(u)
        if size < 1e-8:
            continue
        u = u / size
        _, normal, _, dist = tree.ray_cast(v - reach * u, u, reach + gap)
        if normal is not None and np.dot(normal, u) > 0.15:
            out[i] -= u * min(reach, reach + gap - dist)
    return out


def hinged_support(points, pivot, angle, bounds):
    """Flex an upright support around its local transverse X axis, preserving its base."""
    p = np.asarray(points, float)
    if bounds[1] <= bounds[0] or p.shape[-1] != 3:
        raise ValueError("invalid support")
    t = np.clip((p[..., 2] - bounds[0]) / (bounds[1] - bounds[0]), 0, 1)
    a = t * t * (3 - 2 * t) * angle
    v = p - pivot
    y, z = v[..., 1], v[..., 2]
    return (
        np.stack(
            (v[..., 0], y * np.cos(a) - z * np.sin(a), z * np.cos(a) + y * np.sin(a)),
            axis=-1,
        )
        + pivot
    )


def span_history(samples, paths):
    """World-space arc, endpoint chord and residual slack along material paths."""
    p = np.asarray(samples, float)
    ids = np.asarray(paths)
    if (
        p.ndim != 3
        or p.shape[-1] != 3
        or ids.ndim != 2
        or ids.shape[1] < 2
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or ids.max() >= p.shape[1]
    ):
        raise ValueError("expected frames and indexed polylines")
    q = p[:, ids]
    if not np.isfinite(q).all():
        raise ValueError("nonfinite paths")
    arc = np.linalg.norm(np.diff(q, axis=2), axis=-1).sum(axis=2)
    chord = np.linalg.norm(q[:, :, 0] - q[:, :, -1], axis=-1)
    return dict(arc=arc, chord=chord, excess=arc - chord)


def assembly_cage(root, objects, lower, upper, resolution, deform, *, name="Fit cage"):
    """Shared editable local-space lattice for meshes and curves in a rigid assembly."""
    import bpy
    from mathutils import Vector

    lo, hi = np.asarray(lower, float), np.asarray(upper, float)
    if np.any(hi <= lo) or min(resolution) < 2:
        raise ValueError("invalid cage")
    data = bpy.data.lattices.new(name)
    data.points_u, data.points_v, data.points_w = resolution
    cage = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(cage)
    cage.parent = root
    base = np.array([tuple(p.co) for p in data.points])
    cage.scale = (hi - lo) / np.ptp(base, axis=0)
    cage.location = lo - base.min(0) * np.array(cage.scale)
    xyz = base * np.array(cage.scale) + np.array(cage.location)
    q = np.asarray(deform(xyz))
    if q.shape != xyz.shape or not np.isfinite(q).all():
        raise ValueError("invalid cage deformation")
    for pt, v in zip(data.points, (q - np.array(cage.location)) / np.array(cage.scale)):
        pt.co_deform = Vector(v)
    cage.hide_render = True
    for o in objects:
        if o.type in ("MESH", "CURVE"):
            mod = o.modifiers.new(name, "LATTICE")
            mod.object = cage
            o.modifiers.move(len(o.modifiers) - 1, 0)
    return cage
