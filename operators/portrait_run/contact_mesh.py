"""Blender: report the depth of eye/skin triangle crossings for a specified view."""

import numpy as np


def crossings(points, faces, eye, forward, centers):
    """Return crossing triangle pairs and globe-relative depths in input units.
    Neither a hidden intersection nor a projected overlap alone proves visible leakage.
    """
    from mathutils.bvhtree import BVHTree

    p = np.asarray(points, float)
    f = np.asarray(faces, int)
    flag = np.asarray(eye, bool)
    direction = np.asarray(forward, float)
    if np.linalg.norm(direction) < 1.0e-9 or not flag.any() or flag.all():
        raise ValueError("expected a viewing axis and two material groups")
    direction /= np.linalg.norm(direction)
    eye_ids = np.flatnonzero(flag)
    skin_ids = np.flatnonzero(~flag)
    globe = f[eye_ids]
    skin = f[skin_ids]
    # Cull disjoint AABBs before building the skin tree.
    lo = p[globe].min(axis=(0, 1))
    hi = p[globe].max(axis=(0, 1))
    skin_ids = skin_ids[((p[skin].min(1) <= hi) & (p[skin].max(1) >= lo)).all(1)]
    if not len(skin_ids):
        return np.empty((0, 2), int), np.empty(0)

    def tree(t):
        index, tri = np.unique(t, return_inverse=True)
        return BVHTree.FromPolygons(
            p[index].tolist(), tri.reshape(-1, 3).tolist(), all_triangles=True
        )

    hits = np.asarray(tree(globe).overlap(tree(f[skin_ids])), int).reshape(-1, 2)
    pairs = np.c_[eye_ids[hits[:, 0]], skin_ids[hits[:, 1]]]
    offsets = p[f[pairs[:, 0]]].mean(1)[:, None] - np.asarray(centers)[None]
    nearest = np.linalg.norm(offsets, axis=2).argmin(1)
    return pairs, offsets[np.arange(len(pairs)), nearest] @ direction


def cover_depth(points, faces, pairs, forward):
    """Distance behind nearest head surface of crossing globe triangle centroids.
    Diagnostic only: triangle centers approximate the actual crossing curves.
    """
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector

    axis = Vector(forward).normalized()
    tree = BVHTree.FromPolygons(points.tolist(), faces.tolist(), all_triangles=True)
    length = float(np.linalg.norm(np.ptp(points, axis=0))) + 1
    result = []
    for pos in points[faces[pairs[:, 0]]].mean(1):
        hit = tree.ray_cast(Vector(pos) + length * axis, -axis)
        result.append(length - hit[3] if hit[0] is not None else np.nan)
    return np.array(result)
