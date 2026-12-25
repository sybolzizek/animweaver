"""Surface finish layers. Distances in object units. Keep the carrier untouched."""

import numpy as np
from . import surface_fields as fields, surface_relief, cloth_finish


def triangles(faces):
    f = np.asarray(faces)
    if f.ndim != 2 or f.shape[1] not in (3, 4) or f.dtype.kind not in "iu":
        raise ValueError("expected indexed triangles or quads")
    return f if f.shape[1] == 3 else np.vstack((f[:, [0, 1, 2]], f[:, [0, 2, 3]]))


def fair(
    points, faces, *, passes=4, weight=1.0, sharp=None, lock_boundary=True, volume=False
):
    """Two-pass low pass filter, optional dihedral locks and closed volume correction."""
    x = np.array(points, float, copy=True)
    f = np.asarray(faces)
    t = triangles(f)
    if (
        not len(f)
        or x.ndim != 2
        or x.shape[1] != 3
        or not np.isfinite(x).all()
        or f.min() < 0
        or f.max() >= len(x)
        or passes < 0
    ):
        raise ValueError("bad surface")
    w = np.broadcast_to(np.asarray(weight, float), (len(x),)).copy()
    if not np.isfinite(w).all() or w.min() < 0 or w.max() > 1:
        raise ValueError("invalid influence")
    e, c = np.unique(
        np.sort(np.column_stack((f.ravel(), np.roll(f, 1, axis=1).ravel())), axis=1),
        return_counts=True,
        axis=0,
    )
    if c.max() > 2:
        raise ValueError("non-manifold surface")
    if lock_boundary:
        w[e[c == 1].ravel()] = 0
    if sharp is not None:
        if not 0 < sharp <= np.pi:
            raise ValueError("sharp angle in radians")
        w[fields.measure(x, t, feature_angle=sharp)["edge_distance"] == 0] = 0

    def signed(p):
        a, b, d = p[t].transpose(1, 0, 2)
        return np.sum(np.cross(a, b) * d) / 6

    if volume:
        if c.min() != 2 or not np.all(w == 1):
            raise ValueError("volume requires a free closed shell")
        fields.measure(x, t)
        v = signed(x)
    i, j = np.vstack([e, e[:, ::-1]]).T
    denom = np.maximum(1, np.bincount(i, minlength=len(x)))
    for _ in range(passes):
        for step in (0.48, -0.495):
            mean = np.stack(
                [np.bincount(i, y[j], minlength=len(x)) / denom for y in x.T], 1
            )
            x += step * w[:, None] * (mean - x)
    if volume:
        if signed(x) * v <= 0:
            raise ValueError("collapsed volume")
        x = x.mean(0) + (x - x.mean(0)) * np.cbrt(v / signed(x))
    return x


def profile(distance, width, depth, *, roundness=2):
    """Signed bell section around a curve, field or point set."""
    if np.any(np.asarray(width) <= 0) or roundness < 1:
        raise ValueError("bad falloff")
    return depth * np.exp(-(np.abs(np.asarray(distance) / width) ** roundness))


def sculpt(points, faces, layers, *, mask=1, limit=None, direction=None):
    """Named signed relief layers. Return limited offsets for the shader or audit."""
    x = np.asarray(points, float)
    channels = {
        k: np.broadcast_to(np.asarray(v, float), (len(x),)) for k, v in layers.items()
    }
    if not channels:
        raise ValueError("missing sculpt layers")
    delta = sum(channels.values())
    return surface_relief.displace(
        x,
        triangles(faces),
        gain=np.maximum(delta, 0),
        loss=np.maximum(-delta, 0),
        mask=mask,
        limit=limit,
        direction=direction,
    )


def render_cache(pattern, cache, index, *, n=2, passes=3, depth=0.0, sculpt_fn=None):
    """Subdivide sewn islands together. Transport authored rest relief in local frames.
    The first cache frame must be the authoring pose. No skin collision is implied."""
    x, f, uv, charts = cloth_finish.finish(pattern, cache, index, n=n, depth=depth)
    t = triangles(f)
    if passes:
        x = np.array([fair(p, f, passes=passes) for p in x])
    if sculpt_fn is not None:
        from .surface_edit.detail import transfer_detail

        ref = x[0].copy()
        high = np.asarray(sculpt_fn(ref.copy(), f, charts), float)
        if high.shape != ref.shape or not np.isfinite(high).all():
            raise ValueError("invalid sculpt")
        for k in range(1, len(x)):
            x[k] = transfer_detail(ref, high, x[k], t)["positions"]
        x[0] = high
    return x, f, uv, charts


def edge_finish(obj, radius, *, segments=4, angle=0.55, weighted=True):
    """Local space Blender edge radius with optional per-vertex bevel weights."""
    if segments < 1 or obj.type != "MESH":
        raise ValueError("invalid bevel target")
    r = np.asarray(radius, float)
    if not np.isfinite(r).all() or r.min() < 0 or r.max() == 0:
        raise ValueError("invalid radius")
    if r.ndim:
        if r.shape != (len(obj.data.vertices),):
            raise ValueError("radius per vertex")
        fields.publish(obj, {"bevel_weight_vert": r / r.max()}, prefix="")
    mod = obj.modifiers.new("Edge radii", "BEVEL")
    mod.width = float(r.max())
    mod.segments = segments
    if r.ndim:
        mod.limit_method = "WEIGHT"
        attr = obj.data.attributes.get("bevel_weight_edge") or obj.data.attributes.new(
            "bevel_weight_edge", "FLOAT", "EDGE"
        )
        attr.data.foreach_set(
            "value",
            np.array(
                [
                    min(r[i], r[j]) / r.max()
                    for i, j in (e.vertices for e in obj.data.edges)
                ],
                "f",
            ),
        )
    else:
        mod.limit_method = "ANGLE"
        mod.angle_limit = angle
    mod.harden_normals = weighted
    if weighted:
        obj.modifiers.new("Planar highlights", "WEIGHTED_NORMAL").keep_sharp = True
    return mod


def softbox(name, position, target, size, power, color=(1, 1, 1)):
    import bpy
    from mathutils import Vector

    light = bpy.data.lights.new(name, "AREA")
    light.shape = "RECTANGLE"
    light.size, light.size_y = size
    light.energy = power
    light.color = color
    obj = bpy.data.objects.new(name, light)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = position
    obj.rotation_euler = (
        (Vector(target) - Vector(position)).to_track_quat("-Z", "Y").to_euler()
    )
    return obj


def refine_static(obj, *, spacing, max_cuts=12, voxel=False):
    """Private Blender mesh only. Local pitch, topology-changing before binding.
    Optional voxel remesh for closed solids, otherwise split long edges in bands."""
    import bmesh
    import bpy

    me = obj.data
    if (
        obj.type != "MESH"
        or obj.mode != "OBJECT"
        or me.users != 1
        or me.shape_keys
        or obj.modifiers
        or obj.vertex_groups
        or spacing <= 0
        or max_cuts < 1
    ):
        raise ValueError("expected unbound static mesh and positive pitch")
    if voxel:
        me.remesh_voxel_size = spacing
        with bpy.context.temp_override(object=obj, active_object=obj):
            if "FINISHED" not in bpy.ops.object.voxel_remesh():
                raise RuntimeError("voxel remesh failed")
        return
    bm = bmesh.new()
    try:
        bm.from_mesh(me)
        # Split only the edges above pitch. Limit total subdivision per axis.
        for _ in range(int(np.floor(np.log2(max_cuts + 1)))):
            edges = [e for e in bm.edges if e.calc_length() > spacing]
            if not edges:
                break
            bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True)
        bm.normal_update()
        bm.to_mesh(me)
        me.update()
    finally:
        bm.free()


def extend_base(obj, level, *, max_gap, tolerance=1e-5):
    """Extend a planar bottom course vertically to a known world Z support.
    Intended for plinths before beveling. No implicit raycast or object translation."""
    if (
        obj.type != "MESH"
        or obj.mode != "OBJECT"
        or obj.data.users != 1
        or obj.data.shape_keys
        or obj.vertex_groups
        or not np.isfinite([level, max_gap, tolerance]).all()
        or min(max_gap, tolerance) <= 0
    ):
        raise ValueError("expected private static mesh and finite support")
    m = np.array(obj.matrix_world)
    p = np.array([v.co[:] for v in obj.data.vertices])
    z = p @ m[2, :3] + m[2, 3]
    gap = z.min() - level
    if not tolerance < gap <= max_gap:
        return 0.0
    mask = z <= z.min() + tolerance
    if mask.sum() < 3 or mask.all():
        raise ValueError("no planar base")
    p[mask] -= np.linalg.solve(m[:3, :3], [0, 0, gap])
    obj.data.vertices.foreach_set("co", p.astype("f").ravel())
    obj.data.update()
    return float(gap)


def contact_finish(
    cache, faces, skin, tri, *, thickness=0.0, clearance=0.002, limit=0.024, rounds=5
):
    """Blender postpass before trim binding. Reject corrections that increase crossings.
    Counts refer to the source sheet. Audit modifier output separately."""
    from .garment_motion import resolve_crossings
    from mathutils.bvhtree import BVHTree

    if (
        thickness < 0
        or not 0 < clearance + thickness / 2 < limit
        or not len(cache)
        or len(cache) != len(skin)
    ):
        raise ValueError("invalid contact inputs")
    out = np.array(cache, dtype=float, copy=True)
    report = []
    for k, (x, b) in enumerate(zip(out, skin)):
        tree = BVHTree.FromPolygons(b.tolist(), tri.tolist(), all_triangles=True)
        before = len(tree.overlap(BVHTree.FromPolygons(x.tolist(), faces.tolist())))
        y, after = (
            (x, 0)
            if not before
            else resolve_crossings(
                x,
                faces,
                b,
                tri,
                margin=clearance + thickness / 2,
                limit=limit,
                rounds=rounds,
            )
        )
        accepted = after < before
        report.append(
            dict(
                before=before,
                remaining=after if accepted else before,
                corrected=accepted,
            )
        )
        if accepted:
            out[k] = y
    return out, report


def _cage_points(obj):
    """Sample the evaluated cage before its render-only modifier tail."""
    import bpy
    from .body_bind import rest_points

    tail = []
    for m in reversed(list(obj.modifiers)):
        if m.type not in {
            "SUBSURF",
            "SOLIDIFY",
            "WEIGHTED_NORMAL",
            "NORMAL_EDIT",
            "TRIANGULATE",
        }:
            break
        if m.show_viewport:
            tail.append(m)
    try:
        for m in tail:
            m.show_viewport = False
        ob = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        if len(ob.data.vertices) != len(obj.data.vertices):
            raise ValueError("Changing carrier topology")
        return rest_points(ob).astype(float)
    finally:
        for m in tail:
            m.show_viewport = True


def protect_visibility(
    obj, source, views, *, radius=0.018, feather=0.030, stretch=None
):
    """Return the baked deformation locally towards the approved source.

    Use matching source and dressed_motion copy at the reviewed pose. A
    visibility veto supplies both covered and covering surface observations.
    Inspect the replacement render and contacts before keeping the keys.
    Inherit the layer strain budget relative to the uncorrected pose, allowing
    existing deformation and preserving unmodified vertices.
    """
    from .garment_grain import _tri
    from .garment_motion import _guard_strain, _topology

    if (
        not np.isfinite([radius, feather]).all()
        or radius < 0
        or feather <= 0
        or obj == source
        or obj.pass_index <= 0
        or obj.pass_index != source.pass_index
        or obj.type != "MESH"
        or source.type != "MESH"
        or len(obj.data.vertices) != len(source.data.vertices)
        or len(obj.data.polygons) != len(source.data.polygons)
        or any(
            a.vertices[:] != b.vertices[:]
            for a, b in zip(obj.data.polygons, source.data.polygons)
        )
    ):
        raise ValueError("Expected a matching source and baked copy")
    samples = [
        p
        for obs in views.values()
        for r in obs.values()
        if "occlusion" in r["veto"]
        for index, points in r["issues"]["occlusion"]["world"].items()
        if int(index) == obj.pass_index
        for p in points
    ]
    if not samples:
        return None, dict(moved=0)
    if np.shape(samples) != (len(samples), 3) or not np.isfinite(samples).all():
        raise ValueError("Invalid visibility observations")
    before, now = _cage_points(source), _cage_points(obj)
    tri = _tri(obj.data)
    surfaces = [fields.surface_tree(x, tri) for x in (before, now)]
    seeds = set()
    for p in samples:
        hit = min((tree.find_nearest(p) for tree in surfaces), key=lambda x: x[3])
        if hit[3] <= radius + feather:
            seeds.update(tri[hit[2]])
    edges = np.asarray([e.vertices[:] for e in obj.data.edges])
    dist = fields.edge_distance(now, edges, seeds)
    delta = (before - now) * fields.field_range(dist, radius + feather, radius)[:, None]
    size = np.linalg.norm(delta, axis=1)
    if size.max() < 1.0e-7:
        return None, dict(moved=0)
    delta[size == 0] = (0, 0, 1)
    q, _ = surface_relief.displace(now, tri, direction=delta, gain=size, min_ratio=0.25)
    if stretch is None:
        stretch = obj.get("aw_fit_stretch")
    limited = 0
    if stretch is not None:
        if not np.isfinite(stretch) or stretch < 0:
            raise ValueError("Invalid layer stretch budget")
        topology = _topology(_tri(source.data), len(before))
        a, b = topology[1].T
        layer = dict(
            edges=topology[1],
            topology=topology,
            rest=before,
            stretch=stretch,
            lock=size <= 1.0e-7,
            lengths=np.linalg.norm(before[b] - before[a], axis=1),
        )
        limited = _guard_strain(now, q, layer, float(size.max()))
    moved = np.linalg.norm(q - now, axis=1)
    key, frame = _exposure_key(obj, "Restore visibility", q - now)
    return key, dict(
        strain_limited=limited,
        moved=int((moved > 1.0e-7).sum()),
        frame=frame,
        peak_mm=float(moved.max() * 1000),
    )


def visible_clearance(obj, views, *, gap=0.003, reach=0.016, limit=0.009, slope=0.22):
    """Propose a removable, one-exposure correction on a baked garment cage.

    Pass review_take(... )["reports"][take] for the current frame. Use a
    unique positive cover pass_index, world metres, and outward winding.
    Only use for closed coverage, never decorative windows. Re-render to
    verify, including the other views. Original key values stay untouched.
    """
    from .garment_grain import _tri
    from .garment_motion import _Support, _topology
    from .surface_stack import envelope

    if (
        not np.isfinite([gap, reach, limit, slope]).all()
        or not 0 < gap <= limit <= reach
        or slope <= 0
        or obj.type != "MESH"
        or obj.pass_index <= 0
    ):
        raise ValueError(
            "Use a private baked layer with a positive ID and valid limits"
        )
    samples = [
        p
        for observation in views.values()
        for region in observation.values()
        for island in region["metrics"].get("windows", [])
        if island["cover"] == obj.pass_index
        for p in island["world"]
    ]
    if not samples:
        return None, dict(samples=0, moved=0)
    if np.shape(samples) != (len(samples), 3) or not np.isfinite(samples).all():
        raise ValueError("Invalid world samples")
    points = _cage_points(obj)
    tri = _tri(obj.data)
    if obj.matrix_world.to_3x3().determinant() < 0:
        tri = tri[:, ::-1]
    support = _Support(points, _topology(tri, len(points)))
    _, distance, _, faces = support.sample(np.asarray(samples), reach, with_faces=True)
    height = np.zeros(len(points))
    hits = len(faces)
    np.maximum.at(height, tri[faces].ravel(), np.repeat(gap + distance, 3))
    if not height.any():
        return None, dict(samples=len(samples), hits=hits, moved=0)
    lift = envelope(points, tri, np.minimum(height, limit), slope)
    q, info = surface_relief.displace(points, tri, gain=lift, min_ratio=0.6)
    key, frame = _exposure_key(obj, "Visible clearance", q - points)
    return key, dict(
        samples=len(samples),
        hits=hits,
        moved=int(np.count_nonzero(lift)),
        peak_mm=float(info["offset"].max() * 1000),
        frame=frame,
    )


def _exposure_key(obj, name, world_delta):
    import bpy
    from .garment_grain import _fold_peak, _read
    from .take_lead import _curves

    if (
        obj.data.users != 1
        or not obj.data.shape_keys
        or not obj.data.shape_keys.use_relative
        or any(
            m.type
            not in {
                "SUBSURF",
                "SOLIDIFY",
                "WEIGHTED_NORMAL",
                "NORMAL_EDIT",
                "TRIANGULATE",
            }
            for m in obj.modifiers
        )
    ):
        raise ValueError("Use a private baked layer")
    inv = np.linalg.inv(np.asarray(obj.matrix_world)[:3, :3])
    key = obj.shape_key_add(name=name, from_mix=False)
    scene = bpy.context.scene
    frame = scene.frame_current + scene.frame_subframe
    try:
        delta = world_delta @ inv.T
        basis = _read(key.relative_key.data, "co")
        key.data.foreach_set("co", (basis + delta).astype("f").ravel())
        begin, end = frame - 1, frame + 1
        animation = obj.data.shape_keys.animation_data
        if animation and animation.action:
            for curve in _curves(animation.action):
                for point in curve.keyframe_points:
                    time = point.co.x
                    if begin < time < frame - 1.0e-4:
                        begin = time
                    if frame + 1.0e-4 < time < end:
                        end = time
        _fold_peak(key, begin, frame, end)
        key.value = 1.0
        obj.data.update()
    except Exception:
        obj.shape_key_remove(key)
        raise
    return key, frame


def audit_layers(scene, support, layers, frames):
    """BVH intersections after evaluation, in world space. Restore the timeline."""
    import bpy
    from mathutils.bvhtree import BVHTree
    from .blender_motion import _restore_frame
    from .shot_clock import set_source_time

    def evaluated(o):
        ob = o.evaluated_get(graph)
        me = ob.data
        return BVHTree.FromPolygons(
            [ob.matrix_world @ v.co for v in me.vertices],
            [p.vertices[:] for p in me.polygons],
        )

    result = {}
    layers = list(layers)
    with _restore_frame(scene):
        for k in frames:
            set_source_time(scene, k)
            graph = bpy.context.evaluated_depsgraph_get()
            tree = evaluated(support)
            result[k] = {o.name: len(tree.overlap(evaluated(o))) for o in layers}
    return result
