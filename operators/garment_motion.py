"""Clear a moving outer layer against evaluated inner garments before finishing."""

import numpy as np
from .freeform import unit
from .native_drape import outward
from .tailoring import collision_surface


def clear_layer(
    points,
    faces,
    directions,
    obstacles,
    frames,
    *,
    gap,
    reach,
    max_change=None,
    slope=None,
    strict=True,
):
    """World-space arrays, outward directions, one sample per supplied frame.
    max_change bounds lift change per frame, slope limits lift differences across edges.
    Input and obstacles are untouched. Recheck after adding thickness or subdivision.
    """
    import bpy
    from mathutils.bvhtree import BVHTree
    from .surface_stack import envelope

    p = np.asarray(points, float)
    f = np.asarray(faces)
    frames = list(frames)
    obstacles = list(obstacles)
    if (
        p.ndim != 3
        or p.shape[0] != len(frames)
        or not frames
        or p.shape[-1] != 3
        or not np.isfinite(p).all()
        or not obstacles
        or not 0 < gap < reach
        or not np.isfinite(reach)
        or f.ndim != 2
        or f.shape[1] not in (3, 4)
        or not len(f)
        or f.dtype.kind not in "iu"
        or f.min() < 0
        or f.max() >= p.shape[1]
        or any(not isinstance(i, (int, np.integer)) for i in frames)
        or np.any(np.diff(np.asarray(frames, float)) <= 0)
        or (max_change is not None and (not np.isfinite(max_change) or max_change < 0))
    ):
        raise ValueError("Invalid layer, frame order or reach")
    n = unit(np.broadcast_to(directions, p.shape))
    triangles = f if f.shape[1] == 3 else np.vstack([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
    indices = triangles.tolist()
    scene = bpy.context.scene
    old = scene.frame_current, scene.frame_subframe
    heights = np.empty(p.shape[:2])

    def count(tree, x):
        return len(
            tree.overlap(BVHTree.FromPolygons(x.tolist(), indices, all_triangles=True))
        )

    before = []
    after = []
    try:
        for i, frame in enumerate(frames):
            scene.frame_set(int(frame))
            tree = collision_surface(obstacles)
            before.append(count(tree, p[i]))
            fixed = outward(
                p[i], n[i], tree, gap=gap, reach=reach, faces=triangles, passes=2
            )
            heights[i] = np.maximum(0, ((fixed - p[i]) * n[i]).sum(1))
        # A maximum envelope preserves required clearances, unlike averaging.
        if max_change is not None:
            for order in (range(1, len(frames)), range(len(frames) - 1, 0, -1)):
                for i in order:
                    a, b = (i - 1, i) if order.step > 0 else (i, i - 1)
                    heights[b] = np.maximum(
                        heights[b],
                        heights[a] - max_change * (frames[i] - frames[i - 1]),
                    )
        if slope is not None:
            for i, h in enumerate(heights):
                heights[i] = envelope(p[0], triangles, h, slope)
        result = p + n * heights[..., None]
        for i, frame in enumerate(frames):
            scene.frame_set(int(frame))
            tree = collision_surface(obstacles)
            after.append(count(tree, result[i]))
        report = dict(before=before, after=after, peak_lift=float(heights.max()))
        if strict and (any(after) or heights.max() > reach):
            raise ValueError(f"Unresolved layer: {report}")
        return result, report
    finally:
        scene.frame_set(old[0], subframe=old[1])


def contact_cache(points, faces, body, triangles, *, gap=0.004, limit=0.03, passes=4):
    """Correct residual cloth/skin proximity with a bounded, diffused motion.
    Opposing contact walls may be infeasible. Audit the final render mesh.
    """
    from mathutils.bvhtree import BVHTree

    if not 0 < gap < limit or len(points) != len(body) or passes < 1:
        raise ValueError("invalid contact sequence")
    f = np.asarray(faces)
    p = np.asarray(points, float)
    delta = np.zeros_like(p)
    i, j = f.ravel(), np.roll(f, 1, axis=1).ravel()
    i, j = np.r_[i, j], np.r_[j, i]
    degree = np.maximum(1, np.bincount(i, minlength=p.shape[1]))[:, None]
    tri = np.asarray(triangles).tolist()
    for t, (skin, x) in enumerate(zip(body, p)):
        bvh = BVHTree.FromPolygons(skin.tolist(), tri, all_triangles=True)
        d = delta[t]
        active = np.arange(len(x))
        for step in range(passes):
            spread = np.zeros_like(d)
            np.add.at(spread, i, d[j])
            d[:] = 0.63 * d + 0.37 * spread / degree
            for k in active:
                pt = x[k] + d[k]
                hit, n, _, dist = bvh.find_nearest(pt, limit)
                if hit is None:
                    continue
                height = n.dot(pt - np.asarray(hit))
                if height < gap:
                    d[k] += np.asarray(n) * (gap - height)
            d /= np.maximum(1, np.linalg.norm(d, axis=1, keepdims=True) / limit)
            active = np.flatnonzero(np.linalg.norm(d, axis=1) > 1e-6)
            if not len(active):
                break
    delta[1:-1] = 0.15 * delta[:-2] + 0.70 * delta[1:-1] + 0.15 * delta[2:]
    return p + delta


def resolve_crossings(points, faces, skin, tri, *, margin=0.002, limit=0.019, rounds=5):
    """Local triangle-intersection cleanup after refinement. Keep unresolved counts."""
    from mathutils.bvhtree import BVHTree

    if not 0 < margin < limit or rounds < 1:
        raise ValueError("bad clearance")
    tree = BVHTree.FromPolygons(skin.tolist(), tri.tolist(), all_triangles=True)
    f = faces.tolist()
    x = points.astype(float).copy()
    for j in range(rounds + 1):
        pairs = tree.overlap(BVHTree.FromPolygons(x.tolist(), f))
        if not pairs or j == rounds:
            break
        touched = np.unique([a for _, a in pairs])
        ids = np.unique(faces[touched])
        for k in ids:
            hit, n, _, _ = tree.find_nearest(x[k])
            h = n.dot(x[k] - np.asarray(hit))
            if h < margin:
                x[k] += np.asarray(n) * (margin - h)
        delta = x - points
        x = points + delta / np.maximum(
            1, np.linalg.norm(delta, axis=1, keepdims=True) / limit
        )
    return x, len(pairs)
