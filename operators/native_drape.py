"""Sequential native Blender cloth solves with animated guides and explicit collider sets."""

import numpy as np


def collision_set(objects, name, *, gap=0.004, friction=4):
    import bpy

    group = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(group)
    for ob in objects:
        group.objects.link(ob)
        if not any(m.type == "COLLISION" for m in ob.modifiers):
            ob.modifiers.new("Contact", "COLLISION")
        ob.collision.thickness_outer = gap
        ob.collision.cloth_friction = friction
    return group


def simulate(
    guides,
    faces,
    pins,
    colliders,
    *,
    quality=6,
    gap=0.005,
    self_gap=0.006,
    bending=0.45,
    mass=0.15,
):
    """Input/output world space samples, one per scene frame starting at frame_start."""
    import bpy
    from .guided_cloth import capture

    g = np.asarray(guides, float)
    w = np.broadcast_to(np.asarray(pins, float), g.shape[1:-1]).ravel()
    if (
        g.ndim < 3
        or g.shape[-1] != 3
        or len(g) < 2
        or not np.isfinite(g).all()
        or not np.isfinite(w).all()
        or (w < 0).any()
        or (w > 1).any()
    ):
        raise ValueError("invalid guides")
    s = bpy.context.scene
    start = s.frame_start
    if start + len(g) - 1 > s.frame_end:
        raise ValueError("simulation exceeds timeline")
    prev = s.frame_current
    s.frame_set(start)
    mesh = bpy.data.meshes.new("Solver")
    ob = bpy.data.objects.new("Solver", mesh)
    s.collection.objects.link(ob)
    try:
        mesh.from_pydata(g[0].reshape(-1, 3).tolist(), [], np.asarray(faces).tolist())
        mesh.update()
        capture(ob, g, start)
        group = ob.vertex_groups.new(name="Anchors")
        for i in np.flatnonzero(w):
            group.add([int(i)], float(w[i]), "REPLACE")
        mod = ob.modifiers.new("Native fabric", "CLOTH")
        cfg = mod.settings
        cfg.vertex_group_mass = group.name
        cfg.quality = quality
        cfg.mass = mass
        cfg.bending_stiffness = bending
        cfg.tension_stiffness = 36
        cfg.compression_stiffness = 32
        cfg.shear_stiffness = 16
        cfg.air_damping = 2.5
        col = mod.collision_settings
        col.collection = colliders
        col.use_collision = True
        col.collision_quality = 4
        col.distance_min = gap
        col.use_self_collision = self_gap > 0
        if self_gap > 0:
            col.self_distance_min = self_gap
        mod.point_cache.frame_start = start
        mod.point_cache.frame_end = start + len(g) - 1
        out = np.empty(g.shape, "f")
        for i in range(len(g)):
            s.frame_set(start + i)
            ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
            ev.data.vertices.foreach_get("co", out[i].ravel())
            if not np.isfinite(out[i]).all():
                raise ArithmeticError("nonfinite solve")
            if i % 24 == 0:
                print("native cloth", i + 1, flush=True)
        return out
    finally:
        bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.meshes.remove(mesh)
        s.frame_set(prev)


def outward(points, directions, tree, *, gap, reach, faces=None, passes=2):
    """Project vertices plus face-centre penetration residuals against a one-sided snapshot."""
    from .tailoring import contact_project
    from .freeform import unit

    p = np.asarray(points, float).copy()
    d = unit(np.broadcast_to(directions, p.shape))
    f = None if faces is None else np.asarray(faces, int)
    for _ in range(passes):
        p = contact_project(p, d, tree, gap, reach)
        if f is None:
            break
        c = p[f].mean(1)
        n = unit(d[f].mean(1))
        delta = contact_project(c, n, tree, gap, reach) - c
        lift = np.zeros(len(p))
        np.maximum.at(
            lift, f.ravel(), np.repeat(np.maximum(0, (delta * n).sum(1)), f.shape[1])
        )
        p += lift[:, None] * d
    return p


def relax_contact(points, rest, faces, project, *, pins=None, stretch=0.08, passes=12):
    """Alternate upper edge-length bounds with contact. Report unresolved constraints.
    project(q) must return corrected positions. Hard pins retain their input coordinates.
    """
    p = np.array(points, float, copy=True)
    r = np.asarray(rest, float)
    f = np.asarray(faces)
    if (
        p.shape != r.shape
        or p.ndim != 2
        or p.shape[1] != 3
        or f.ndim != 2
        or f.shape[1] < 3
        or not len(f)
        or f.dtype.kind not in "iu"
        or f.min() < 0
        or f.max() >= len(p)
        or not np.isfinite(p).all()
        or not np.isfinite(r).all()
        or not np.isfinite(stretch)
        or stretch < 0
        or passes < 1
    ):
        raise ValueError("invalid mesh or relaxation")
    lock = np.zeros(len(p), bool) if pins is None else np.asarray(pins, bool)
    if lock.shape != (len(p),):
        raise ValueError("invalid pins")
    i, j = np.unique(
        np.sort(np.stack((f, np.roll(f, -1, axis=1)), axis=-1).reshape(-1, 2), axis=1),
        axis=0,
    ).T
    lengths = np.linalg.norm(r[i] - r[j], axis=1)
    if (lengths <= 0).any():
        raise ValueError("zero rest length")
    limit = lengths * (1 + stretch)
    free = (~lock).astype(float)
    inv = 1 / np.maximum(1, free[i] + free[j])
    original = p.copy()
    for step in range(passes + 1):
        q = np.asarray(project(p.copy()), float)
        if q.shape != p.shape or not np.isfinite(q).all():
            raise ValueError("invalid projector")
        conflict = np.linalg.norm(q[lock] - original[lock], axis=1).max(initial=0)
        p = q.copy()
        p[lock] = original[lock]
        d = p[j] - p[i]
        current = np.linalg.norm(d, axis=1)
        active = current > limit + 1e-8
        if step == passes or not active.any():
            break
        change = (
            d * (inv * np.maximum(0, 1 - limit / np.maximum(current, 1e-12)))[:, None]
        )
        corr = np.zeros_like(p)
        np.add.at(corr, i, change)
        np.add.at(corr, j, -change)
        degree = np.bincount(np.r_[i[active], j[active]], minlength=len(p))
        p += corr * (free / np.maximum(degree, 1))[:, None]
    return p, dict(
        excess_edges=int(active.sum()),
        peak_ratio=float((current / lengths).max()),
        pin_conflict=float(conflict),
    )

def fit_shell(points, faces, support, *, gap, passes=8):
    """Fit an assembled shell to an outward-oriented closed BVH in the same space.
    Diffuse corrections rather than smoothing the designed silhouette. Vertex
    clearance is approximate at concavities. Check face crossings separately.
    """
    p = np.asarray(points, float)
    f = np.asarray(faces)
    if (p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all()
            or f.ndim != 2 or f.shape[1] < 3 or not len(f)
            or f.dtype.kind not in 'iu' or f.min() < 0 or f.max() >= len(p)
            or not np.isfinite(gap) or gap <= 0 or passes < 1):
        raise ValueError("Expected a finite mesh and positive clearance")
    a, b = f.ravel(), np.roll(f, 1, axis=1).ravel()
    i, j = np.r_[a,b], np.r_[b,a]
    count = np.maximum(1, np.bincount(i, minlength=len(p)))[:, None]
    delta = np.zeros_like(p)
    for step in range(passes):
        if step:
            total = np.zeros_like(p)
            np.add.at(total, i, delta[j])
            delta = 0.25 * delta + 0.75 * total / count
        for k, v in enumerate(p + delta):
            hit, n, _, _ = support.find_nearest(v)
            if hit is None:
                raise ValueError("Empty support")
            d = n.dot(v - np.asarray(hit))
            if d < gap:
                delta[k] += np.asarray(n) * (gap - d)
    return p + delta


def resettle(
    pattern,
    coarse,
    index,
    weights,
    colliders,
    *,
    frames,
    subdivision,
    coarse_mass,
    self_gap,
    **settings,
):
    """Native static remesh pass. Preserve the coarse solver's total vertex
    mass budget and cap collision radius by the shortest local grid spacing
    (5th percentile to ignore isolated degenerate cells). Metric units.
    """
    from .cloth_finish import finish

    if frames < 2 or coarse_mass <= 0 or self_gap < 0 or subdivision < 1:
        raise ValueError("Invalid resettling parameters")
    x, faces, uv, charts = finish(pattern, coarse[None], index, n=subdivision, depth=0)
    pins = np.zeros(x.shape[1])
    for name, mask in weights.items():
        ids = charts[name]
        w = np.broadcast_to(mask, ids.shape)
        np.maximum.at(pins, ids, w)
    edge = np.linalg.norm(x[0, faces] - x[0, np.roll(faces, 1, axis=1)], axis=-1)
    clearance = float(min(self_gap, 0.52 * np.percentile(edge, 5)))
    mass = coarse_mass * len(coarse) / len(pins)
    result = simulate(
        np.broadcast_to(x, (frames, len(pins), 3)),
        faces,
        pins,
        colliders,
        mass=mass,
        self_gap=clearance,
        **settings,
    )
    return result[-1], faces, uv, charts
