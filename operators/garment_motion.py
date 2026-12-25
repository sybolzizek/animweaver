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
    from .blender_motion import _restore_frame
    from .shot_clock import set_source_time
    from .surface_stack import envelope

    p = np.asarray(points, float)
    f = np.asarray(faces)
    frames = list(map(float, frames))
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
        or not np.isfinite(frames).all()
        or np.any(np.diff(np.asarray(frames, float)) <= 0)
        or (max_change is not None and (not np.isfinite(max_change) or max_change < 0))
    ):
        raise ValueError("Invalid layer, frame order or reach")
    n = unit(np.broadcast_to(directions, p.shape))
    triangles = f if f.shape[1] == 3 else np.vstack([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
    indices = triangles.tolist()
    scene = bpy.context.scene
    heights = np.empty(p.shape[:2])

    def count(tree, x):
        return len(
            tree.overlap(BVHTree.FromPolygons(x.tolist(), indices, all_triangles=True))
        )

    before = []
    after = []
    with _restore_frame(scene):
        for i, frame in enumerate(frames):
            set_source_time(scene, frame)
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
            set_source_time(scene, frame)
            tree = collision_surface(obstacles)
            after.append(count(tree, result[i]))
        report = dict(before=before, after=after, peak_lift=float(heights.max()))
        if strict and (any(after) or heights.max() > reach):
            raise ValueError(f"Unresolved layer: {report}")
        return result, report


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


def _topology(faces, count):
    """Unique stretch edges and a boundary flag per oriented triangle edge."""
    f = np.asarray(faces)
    if (
        f.ndim != 2
        or f.shape[1] != 3
        or not len(f)
        or f.dtype.kind not in "iu"
        or f.min() < 0
        or f.max() >= count
    ):
        raise ValueError("Expected indexed triangles")
    edges = np.stack((f, np.roll(f, -1, axis=1)), axis=2).reshape(-1, 2)
    unique, index, degree = np.unique(
        np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    return f, unique, (degree[index] == 1).reshape(f.shape)


class _Support:
    """One frame of a single-sided surface. Open hems have no infinite extension."""

    def __init__(self, points, topology):
        from mathutils.bvhtree import BVHTree

        self.points = points
        self.f, _, self.border = topology
        self.tree = BVHTree.FromPolygons(
            points.tolist(), self.f.tolist(), all_triangles=True
        )

    def sample(self, points, reach, *, with_faces=False):
        rows = []
        nearest = self.tree.find_nearest
        for i, p in enumerate(points.tolist()):
            hit, n, face, _ = nearest(p, reach)
            if hit is not None:
                rows.append((i, face, *hit, *n))
        if not rows:
            empty = np.empty(0, int), np.empty(0), np.empty((0, 3))
            return (*empty, empty[0]) if with_faces else empty
        result = np.asarray(rows)
        ids, face = result[:, :2].astype(int).T
        normal = result[:, 5:]
        height = ((points[ids] - result[:, 2:5]) * normal).sum(1)
        # Reject orthogonal projections across a free edge. Do not reject
        # projections onto a shared ridge just because its face is oblique.
        valid = (normal * normal).sum(1) > 0
        for side in range(3):
            k = np.flatnonzero(self.border[face, side])
            if not len(k):
                continue
            a = self.points[self.f[face[k], side]]
            b = self.points[self.f[face[k], (side + 1) % 3]]
            inward = np.cross(normal[k], b - a)
            valid[k] &= ((points[ids[k]] - a) * inward).sum(
                1
            ) >= -1e-7 * np.linalg.norm(inward, axis=1)
        values = ids[valid], height[valid], normal[valid]
        return (*values, face[valid]) if with_faces else values


def _layer_data(spec, frames, gap, limit, inertia, fps):
    from .guide_motion import layered_follow
    from .soft_motion import lag

    hair = spec.get("kind", "cloth") == "hair"
    guides = hair and spec.get("faces") is None
    source = np.asarray(spec["points"], float)
    p = source[None] if source.ndim == 2 + guides else source
    g = float(spec.get("gap", gap))
    weight = float(spec.get("inertia", inertia))
    stretch = float(spec.get("stretch", 0.035 if hair else 0.12))
    if (
        p.ndim != 3 + guides
        or len(p) != frames
        or not p.size
        or p.shape[-1] != 3
        or not np.isfinite(p).all()
        or not 0 < g < limit
        or not 0 <= weight <= 1
        or not np.isfinite(stretch)
        or stretch < 0
        or spec.get("kind", "cloth") not in ("hair", "cloth")
    ):
        raise ValueError("Invalid layer dimensions, kind or clearance settings")
    rest = np.asarray(spec.get("rest", p[0]), float)
    if rest.shape != p.shape[1:] or not np.isfinite(rest).all():
        raise ValueError("Expected one rest sample with matching topology")
    rest = rest.reshape(-1, 3)
    pins = np.asarray(spec.get("pins", []))
    lock = np.zeros(len(rest), bool)
    if pins.size:
        if (
            pins.ndim != 1
            or pins.dtype.kind not in "iu"
            or pins.min() < 0
            or pins.max() >= len(rest)
        ):
            raise ValueError("Expected fixed vertex indices")
        lock[pins] = True
    if guides:
        count, knots = p.shape[1:3]
        if knots < 2:
            raise ValueError("At least two knots per guide")
        path = np.arange(len(rest)).reshape(count, knots)
        lock[path[:, 0]] = True
        edges = np.column_stack((path[:, :-1].ravel(), path[:, 1:].ravel()))
        topology = None
    else:
        if hair and not lock.any():
            raise ValueError("Hair meshes require root pins")
        topology = _topology(spec["faces"], len(rest))
        edges = topology[1]
    a, b = edges.T
    lengths = np.linalg.norm(rest[b] - rest[a], axis=1)
    if np.any(lengths < 1e-10):
        raise ValueError("Collapsed rest edge")
    # Keep a fixed spatial scale on sparse panels or long guide segments.
    span = np.full(len(rest), limit, float)
    np.maximum.at(span, edges.ravel(), np.repeat(lengths, 2))
    q = p.copy()
    if frames > 1 and weight:
        if guides:
            u = np.linspace(0, 1, knots)
            q = layered_follow(p, weight * u, u, fps=fps)
        else:
            q += weight * (lag(p, fps=fps) - p)
    q = q.reshape(frames, -1, 3)
    p = p.reshape(q.shape)
    q[:, lock] = p[:, lock]
    return dict(
        points=p,
        output=q,
        shape=source.shape,
        hair=hair,
        topology=topology,
        edges=edges,
        lengths=lengths,
        diffusion=(limit / span[:, None]) ** 2,
        lock=lock,
        rest=rest,
        gap=g,
        stretch=stretch,
        inertia=weight,
    )


def _guard_strain(p, q, layer, limit):
    """Give material bounds priority over conflicting projections, locally.

    A pose may already exceed a rest length bound. Permit that much on that
    edge, so the uncorrected input is always an admissible fallback.
    """
    from .contact_wrap import limit_stretch
    from .garment_grain import _smooth

    p = np.asarray(p, dtype=q.dtype)
    edges, stretch, rest = layer["edges"], layer["stretch"], layer["lengths"]
    a, b = edges.T
    source = np.linalg.norm(p[b] - p[a], axis=1)
    # A bent strand's sampled chord may shorten without stretching the fibre.
    # Keep its compression soft, but guard against outright segment collapse.
    floor = 1 / (1 + stretch) if layer["topology"] is not None else 0.2
    low = np.minimum(source, rest * floor)
    high = np.maximum(source, rest * (1 + stretch))
    eps = rest * 1e-7

    def conflicts():
        length = np.linalg.norm(q[b] - q[a], axis=1)
        return (length < low - eps) | (length > high + eps)

    if not conflicts().any():
        return 0
    requested = q.copy()
    lock = layer["lock"]
    # Relax the stressed neighbourhood first. Fade conflicting lifts smoothly
    # along the edge graph instead of pulling a single knot off a short edge.
    for step in range(16):
        bad = conflicts()
        if not bad.any():
            break
        weight = np.zeros(len(p))
        weight[edges[bad].ravel()] = 1
        weight = _smooth(weight, edges, 6)
        if step >= 2:
            q -= 0.15 * weight[:, None] * (q - p)
        local = edges[(weight[a] > 0) | (weight[b] > 0)]
        q[:] = limit_stretch(layer["rest"], q, local, limit=1 + 0.9 * stretch, steps=8)
        q[lock] = p[lock]
        delta = q - p
        q[:] = p + delta / np.maximum(
            1, np.linalg.norm(delta, axis=1, keepdims=True) / limit
        )

    # Rechecking areas matters: a projection can kink a ribbon even when the
    # edge lengths are feasible. Once the damping budget is spent, each pass
    # restores at least one more vertex exactly. Other islands are untouched.
    if layer["topology"] is not None:
        faces = layer["topology"][0]

        def normal(x):
            u, v, w = x[faces].transpose(1, 0, 2)
            return np.cross(v - u, w - u)

        ref = normal(p)
        minimum = 0.2 * (ref * ref).sum(1)
    step = 0
    while step <= 24 + len(p):
        back = np.zeros(len(p), bool)
        back[edges[conflicts()].ravel()] = True
        if layer["topology"] is not None:
            back[faces[(normal(q) * ref).sum(1) < minimum].ravel()] = True
        if not back.any():
            break
        q[back] = p[back] + (0.8 if step < 24 else 0) * (q[back] - p[back])
        step += 1
    else:
        raise RuntimeError("Strain projection failed to restore its source")
    return int(np.count_nonzero(np.linalg.norm(q - requested, axis=1) > 1e-10))


def _fit_frame(layer, t, original, solved, limit, passes):
    from .contact_wrap import limit_stretch
    from .garment_grain import _smooth
    from .surface_relief import displace

    p, q = layer["points"][t], layer["output"][t]
    edges, lock, gap = layer["edges"], layer["lock"], layer["gap"]
    topology = layer["topology"]
    a, b = edges.T

    def strain(x):
        ratio = np.linalg.norm(x[b] - x[a], axis=1) / layer["lengths"]
        tension = np.maximum(0, ratio - 1)
        return dict(
            p95_stretch=float(np.percentile(tension, 95)),
            max_stretch=float(tension.max()),
            max_compression=float(np.maximum(0, 1 - ratio).max()),
        )

    def audit(x, supports):
        mesh = _Support(x, topology) if topology is not None else None
        readings = {}
        for name, support in supports.items():
            ids, h, _ = support.sample(x, limit)
            small = h < gap - 1e-6
            readings[name] = dict(
                sampled=int(len(ids)),
                penetrations=int((h < -1e-6).sum()),
                gap_violations=int(small.sum()),
                pinned_violations=int(small[lock[ids]].sum()),
                min_gap=float(h.min()) if len(h) else None,
                triangle_pairs=len(mesh.tree.overlap(support.tree)) if mesh else None,
            )
            if mesh is None:
                _, mid, _ = support.sample((x[a] + x[b]) * 0.5, limit)
                readings[name].update(
                    midpoint_penetrations=int((mid < -1e-6).sum()),
                    midpoint_gap_violations=int((mid < gap - 1e-6).sum()),
                )
        return readings, mesh

    def lift_centres(support, cells):
        # A coarse face or strand may straddle a convex ridge with all its
        # vertices clear. Share the missing height among the free corners.
        ids, height, normal = support.sample(q[cells].mean(axis=1), limit)
        active = height < gap - 1e-6
        if not active.any():
            return
        corners = cells[ids[active]]
        free = (~lock[corners]).sum(1)
        amount = (gap - height[active]) * cells.shape[1] / np.maximum(1, free)
        delta = np.zeros_like(q)
        np.add.at(
            delta,
            corners.ravel(),
            np.repeat(normal[active] * amount[:, None], cells.shape[1], axis=0),
        )
        degree = np.bincount(corners.ravel(), minlength=len(q))
        q[:] += delta * ((~lock) / np.maximum(1, degree))[:, None]

    before, initial = audit(p, original)
    for step in range(passes):
        if step:
            # Diffuse only the correction, retaining the designed wrinkles.
            delta = q - p
            spread = np.column_stack([_smooth(d, edges, 1) for d in delta.T])
            q += layer["diffusion"] * (spread - delta)
        q[lock] = p[lock]
        q[:] = limit_stretch(
            layer["rest"], q, edges, limit=1 + layer["stretch"], steps=3
        )
        q[lock] = p[lock]
        delta = q - p
        q[:] = p + delta / np.maximum(
            1, np.linalg.norm(delta, axis=1, keepdims=True) / limit
        )
        for support in solved.values():
            ids, h, n = support.sample(q, limit)
            active = (h < gap) & ~lock[ids]
            q[ids[active]] += n[active] * (gap - h[active, None])
            if topology is None:
                lift_centres(support, edges)
        if topology is not None and step == passes - 1:
            mesh = _Support(q, topology)
            for support in solved.values():
                pairs = mesh.tree.overlap(support.tree)
                if pairs:
                    faces = topology[0][np.unique(np.asarray(pairs)[:, 0])]
                    lift_centres(support, faces)
        delta = q - p
        distance = np.linalg.norm(delta, axis=1)
        limited = distance >= limit * (1 - 1e-10)
        q[:] = p + delta / np.maximum(1, distance[:, None] / limit)
    if topology is not None:
        # Backtrack locally rather than folding the shell onto itself.
        direction = q - p
        gain = np.linalg.norm(direction, axis=1)
        direction[gain == 0] = (0, 0, 1)
        q[:], info = displace(
            p, topology[0], direction=direction, gain=gain, min_ratio=0.2
        )
        limited |= info["limited"] > 0
    strain_limited = _guard_strain(p, q, layer, limit)
    after, final = audit(q, solved)
    return (
        initial,
        final,
        dict(
            before=before,
            after=after,
            strain_before=strain(p),
            strain_after=strain(q),
            peak_shift=float(np.linalg.norm(q - p, axis=1).max()),
            limited=int(limited.sum()),
            strain_limited=strain_limited,
        ),
    )


def fit_layers(
    body, body_faces, layers, *, gap=0.003, limit=0.03, passes=4, inertia=0.25, fps=24
):
    """Correct one pose or a uniformly sampled sequence, skin to clothing to hair.

    Use the same space and outward triangle winding. Supply body [V,3] or [T,V,3]
    and ordered dicts with name, points of matching frame count and faces.
    For kind='hair' supply mesh root pins or omit faces and give [G,K,3] or
    [T,G,K,3] guides (first knots fixed). Optional layer fields: rest (one pose),
    pins (vertex indices), colliders (earlier cloth names and/or 'body'), gap,
    inertia (0 disables lag), stretch (fractional edge tolerance).
    On contact conflicts, locally relax back toward the input pose. Mesh edge
    ratios stay in [1/(1+stretch), 1+stretch] or within their input violation.
    Sampled guide chords can shorten to 20%. strain_limited counts the vertices
    changed by this final guard. The after readings include residual conflicts.

    Returns independent arrays by name plus per-frame JSON diagnostics.
    Signed nearest distances are local within limit, also the displacement cap.
    Before uses raw supports and after uses the corrected stack. Counts cover
    vertices and guide midpoints separately. triangle_pairs tests mesh overlap.
    Check residuals including conflicting pins. This discrete solver excludes
    self-collision, swept collision and strand thickness.
    """
    skin = np.asarray(body, float)
    if skin.ndim == 2:
        skin = skin[None]
    if (
        skin.ndim != 3
        or skin.shape[-1] != 3
        or not skin.size
        or not np.isfinite(skin).all()
        or not np.isfinite([gap, limit, fps, inertia]).all()
        or not 0 < gap < limit
        or not 0 <= inertia <= 1
        or fps <= 0
        or not isinstance(passes, int)
        or passes < 1
    ):
        raise ValueError("Invalid body or contact settings")
    topology = _topology(body_faces, skin.shape[1])
    data = {}
    supports = ["body"]
    report = dict(limit=float(limit), fps=float(fps), layers={})
    for spec in layers:
        name = spec["name"]
        if not isinstance(name, str) or not name or name == "body" or name in data:
            raise ValueError("Use a unique layer name other than 'body'")
        colliders = list(spec.get("colliders", supports))
        if not colliders or not set(colliders).issubset(supports):
            raise ValueError("Expected body or previously fitted cloth colliders")
        layer = _layer_data(spec, len(skin), gap, limit, inertia, fps)
        data[name] = layer
        layer["colliders"] = colliders
        if not layer["hair"]:
            supports.append(name)
        report["layers"][name] = dict(
            gap=layer["gap"],
            stretch=layer["stretch"],
            inertia=layer["inertia"],
            frames=[],
        )
    for t, points in enumerate(skin):
        raw = {"body": _Support(points, topology)}
        fixed = raw.copy()
        for name, layer in data.items():
            keys = layer["colliders"]
            initial, final, metrics = _fit_frame(
                layer,
                t,
                {k: raw[k] for k in keys},
                {k: fixed[k] for k in keys},
                limit,
                passes,
            )
            if not layer["hair"]:
                raw[name], fixed[name] = initial, final
            report["layers"][name]["frames"].append(metrics)
    return {name: d["output"].reshape(d["shape"]) for name, d in data.items()}, report
