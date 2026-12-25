"""Evaluate selected pairs with render subdivision levels applied temporarily."""

from contextlib import contextmanager
from .shot_clock import set_source_time
from .tailoring import collision_surface


@contextmanager
def render_levels(objects):
    previous = []
    try:
        for obj in objects:
            for mod in obj.modifiers:
                if (
                    mod.type == "SUBSURF"
                    and mod.show_render
                    and mod.show_viewport
                    and mod.levels != mod.render_levels
                ):
                    previous.append((mod, mod.levels))
                    mod.levels = mod.render_levels
        yield
    finally:
        for mod, level in previous:
            mod.levels = level


def contact_counts(scene, groups, pairs, frames):
    """Count intersecting polygon pairs at the supplied source times, including subframes.

    Keys retain the input times. No hidden-region or depth filtering.
    Mirrors subdivision levels only. Does not measure shader displacement or motion blur.
    """
    from .blender_motion import _restore_frame

    pairs = list(pairs)
    data = {}
    names = {key for pair in pairs for key in pair}
    objects = {name: tuple(groups[name]) for name in names}
    with (
        _restore_frame(scene),
        render_levels({obj for group in objects.values() for obj in group}),
    ):
        for frame in frames:
            set_source_time(scene, frame)
            trees = {key: collision_surface(objects[key]) for key in names}
            data[frame] = {
                f"{a}/{b}": len(trees[a].overlap(trees[b])) for a, b in pairs
            }
    return data


def fold_exposure(
    points, triangles, changed, projection, *, size=(1440, 608), tolerance=0.00008
):
    """Count nonadjacent skin crossings, sampling their sight lines in camera space.

    Pass metre-valued vertices, triangle indices, a boolean point selection and
    Blender's perspective projection matrix. The depth test covers only the
    supplied surface. A visible crossing is a location worth inspecting, not
    a claim of a visible artefact after material evaluation or motion blur.
    """
    import numpy as np
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from mathutils.geometry import intersect_ray_tri

    p, t, m = map(np.asarray, (points, triangles, projection))
    keep = np.asarray(changed, bool)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not np.isfinite(p).all()
        or keep.shape != (len(p),)
        or t.ndim != 2
        or t.shape[1] != 3
        or m.shape != (4, 4)
        or min(size) <= 0
        or tolerance < 0
    ):
        raise ValueError(
            "Need camera-space points, selected vertices, triangles and projection"
        )
    tree = BVHTree.FromPolygons(p.tolist(), t.tolist(), all_triangles=True)
    watch = keep[t].any(1)
    origin = Vector()
    collisions = 0
    span = 0.0
    seen = 0

    def project(x):
        q = m @ np.array([*x, 1.0])
        return (q[:2] / q[3] + 1.0) * 0.5 * size

    for u, v in tree.overlap(tree):
        if u >= v or not (watch[u] or watch[v]) or not set(t[u]).isdisjoint(t[v]):
            continue
        collisions += 1
        both = p[t[[u, v]]]
        if np.min(both[:, :, 2]) >= 0:
            continue
        flat = both.reshape(-1, 3)
        xyz = flat @ m[:, :3].T + m[:, 3]
        if ((xyz[:, :2] < -xyz[:, 3:]).all(0) | (xyz[:, :2] > xyz[:, 3:]).all(0)).any():
            continue
        ends = []
        tri0, tri1 = ([Vector(co) for co in face] for face in both)
        for left, right in ((tri0, tri1), (tri1, tri0)):
            for a, b in zip(left, left[1:] + left[:1]):
                ray = b - a
                if ray.length < 1e-9:
                    continue
                x = intersect_ray_tri(*right, ray.normalized(), a)
                if x is not None and (x - a).length <= ray.length + 1e-7:
                    ends.append(x)
        if len(ends) < 2:
            continue
        a = ends[0]
        b = max(ends, key=lambda pt: (pt - a).length)

        def exposed(pt):
            if pt.z >= 0:
                return False
            uv = project(pt)
            if (uv < 0).any() or (uv >= size).any():
                return False
            d = tree.ray_cast(origin, pt.normalized())[3]
            return d is not None and d + tolerance >= pt.length

        frac = sum(exposed(a.lerp(b, x)) for x in (0.15, 0.5, 0.85)) / 3
        if frac:
            seen += 1
            span += frac * np.linalg.norm(project(a) - project(b))
    return dict(pairs=collisions, exposed=seen, projected_px=float(span))
