"""Recover both optical axes from a UV-baked portrait and re-aim the two ocular shells.
The tear film and all non-eye vertices keep their original skin and expression.
"""

import numpy as np
from .dressed_detail import array
from .wardrobe_balance import transform


def orbit_fit(points, uv, iris=(0.5, 0.5)):
    """Sphere centre plus optical direction for one shell in model space."""
    p = np.asarray(points, dtype=float)
    uv = np.asarray(uv, float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 16 or uv.shape != (len(p), 2):
        raise ValueError("Invalid ocular mesh")
    mean = p.mean(0)
    q = p - mean
    sol, _, rank, _ = np.linalg.lstsq(
        np.c_[2 * q, np.ones(len(p))], (q * q).sum(1), rcond=None
    )
    if rank < 4:
        raise ValueError("Degenerate globe")
    center = mean + sol[:3]
    d = np.linalg.norm(uv - iris, axis=1)
    use = d <= np.partition(d, 12)[12]
    if d[use].max() > 0.09:
        raise ValueError("Missing UV centre")
    a = np.c_[uv[use] - iris, np.ones(use.sum())]
    pupil = np.linalg.lstsq(a, p[use], rcond=None)[0][-1]
    r = np.linalg.norm(p - center, axis=1)
    if np.std(r) > 0.17 * np.mean(r):
        raise ValueError("Non-spherical eye")
    optical = pupil - center
    if np.linalg.norm(optical) < 0.7 * np.mean(r):
        raise ValueError("Ambiguous pupil")
    return center, optical / np.linalg.norm(optical)


def bind_eyes(face, films, rig, bone, *, slot=1, uv_center=(0.5, 0.5)):
    import bpy
    from mathutils import Matrix, Vector
    from .render_layer_bind import field

    if len(films) != 2 or face.parent:
        raise ValueError("Need a skinned portrait and two separate films")
    me = face.data
    ids = np.unique(
        [i for q in me.polygons if q.material_index == slot for i in q.vertices]
    )
    uv = np.zeros((len(me.vertices), 2), "f")
    ii = np.empty(len(me.loops), "i")
    me.loops.foreach_get("vertex_index", ii)
    uv[ii] = array(me.uv_layers.active.data, "uv", 2)
    to_rest = rig.matrix_world.inverted() @ face.matrix_world
    x = transform(to_rest, array(me.vertices, "co"))
    pb = rig.pose.bones[bone]
    rest = pb.bone.matrix_local @ pb.matrix.inverted() @ rig.matrix_world.inverted()
    caps = {f: rest @ f.matrix_world for f in films}
    results = []
    for sign in [-1, 1]:
        indices = ids[x[ids, 0] * sign > 0]
        center, axis = orbit_fit(x[indices], uv[indices], uv_center)
        p = Vector(center)
        cap = min(
            caps,
            key=lambda o: (
                (caps[o] @ Vector(np.mean(array(o.data.vertices, "co"), axis=0))) - p
            ).length,
        )
        mat = caps.pop(cap)
        local_center = Vector(
            np.mean(transform(mat, array(cap.data.vertices, "co")), axis=0)
        )
        ray = (local_center - p).normalized()
        # Duplicated UV shells may disagree at the seam. Use the physical corneal dome axis.
        cloud = transform(mat, array(cap.data.vertices, "co"))
        normal = Vector(np.linalg.eigh(np.cov(cloud.T))[1][:, 0])
        if abs(ray.dot(normal)) < 0.97 or ray.y > -0.65:
            raise ValueError("Decentered cornea")
        axis = ray
        group = field(
            face,
            "Eye rotation " + str(sign),
            np.isin(np.arange(len(x)), indices).astype(float),
        )
        helper = bpy.data.objects.new(group.name, None)
        face.users_collection[0].objects.link(helper)
        helper.parent = rig
        helper.location = p
        helper.empty_display_size = 0.004
        helper.rotation_mode = "QUATERNION"
        hook = face.modifiers.new(group.name, "HOOK")
        hook.object = helper
        hook.vertex_group = group.name
        hook.falloff_type = "NONE"
        hook.matrix_inverse = Matrix.Translation(-p) @ to_rest
        face.modifiers.move(len(face.modifiers) - 1, 0)
        cap.rotation_mode = "QUATERNION"
        results.append((helper, cap, mat, p, Vector(axis)))
    bpy.context.view_layer.update()
    return results


def gaze(pivots, rig, bone, target, frame, *, limit=14.0, weight=1.0):
    import math
    from mathutils import Vector, Matrix, Quaternion

    pb = rig.pose.bones[bone]
    move = rig.matrix_world @ pb.matrix @ pb.bone.matrix_local.inverted()
    forward = Vector((0, -1, 0))
    for pivot, cap, rest, point, axis in pivots:
        v = (move.inverted() @ Vector(target) - point).normalized()
        change = forward.rotation_difference(v)
        toward = (
            Quaternion().slerp(
                change, min(1.0, math.radians(limit) / max(change.angle, 1e-7)) * weight
            )
            @ forward
        )
        q = axis.rotation_difference(toward)
        pivot.rotation_quaternion = q
        cap.matrix_world = (
            move
            @ Matrix.Translation(point)
            @ q.to_matrix().to_4x4()
            @ Matrix.Translation(-point)
            @ rest
        )
        for obj, channel in (
            (pivot, "rotation_quaternion"),
            (cap, "rotation_quaternion"),
            (cap, "location"),
        ):
            obj.keyframe_insert(channel, frame=frame)


def transfer_closure(source, target, fields, source_centers, target_centers, exclude):
    """Register a pair of eyelid correctives to a baked render proxy.
    Use globe separation for scale, then local trimmed ICP on the socket surface.
    The rest pose, eyes, lips and unobserved areas are excluded from deformation.
    """
    from scipy.spatial import cKDTree

    s, t = np.asarray(source, float), np.asarray(target, float)
    a, b = np.asarray(source_centers, float), np.asarray(target_centers, float)
    if a.shape != (2, 3) or a.shape != b.shape or len(fields) != 2:
        raise ValueError("Expected left/right samples")
    span = np.linalg.norm(b[0] - b[1])
    src_span = np.linalg.norm(a[0] - a[1])
    if min(span, src_span) < 1e-7:
        raise ValueError("Collapsed eye baseline")
    scale = span / src_span
    V = (s - a.mean(0)) * scale + b.mean(0)
    live = np.ones(len(t), bool)
    live[np.asarray(exclude, int)] = False
    tree = cKDTree(t[live])
    region = np.min(np.linalg.norm(V[:, None] - b, axis=-1), axis=1) < 0.52 * span
    design = np.c_[s[region], np.ones(region.sum())]
    if np.linalg.matrix_rank(design) < 4:
        raise ValueError("Insufficient socket coverage")
    for _ in range(32):
        d, idx = tree.query(V[region])
        ok = d < 0.078 * span
        if ok.sum() < 32:
            raise ValueError("No registration")
        m = np.linalg.lstsq(design[ok], t[live][idx[ok]], rcond=None)[0]
        V = s @ m[:3] + m[3]
    singular = np.linalg.svd(m[:3], compute_uv=False) / scale
    if singular.min() < 0.78 or singular.max() > 1.26 or np.median(d) > 0.023 * span:
        raise ValueError("Unstable ocular alignment")
    result = []
    for center, field in zip(b, fields):
        delta = np.asarray(field, float) @ m[:3]
        dist = np.linalg.norm(t - center, axis=1)
        ids = np.flatnonzero(live & (dist < 0.455 * span))
        gap, nearest = cKDTree(V[region]).query(t[ids], k=4)
        weights = 1 / (gap**2 + (0.006 * span) ** 2)
        weights /= weights.sum(1)[:, None]
        raw = np.einsum("ij,ijk->ik", weights, delta[region][nearest])
        window = np.clip((0.455 - dist[ids] / span) / 0.104, 0, 1)
        out = np.zeros_like(t)
        out[ids] = raw * (window * window * (3 - 2 * window))[:, None]
        result.append(out)
    return np.asarray(result), float(np.median(d))


def couple_lids(face, rig, bone, followers, deltas, schedule, *, replace=False):
    """Keep eyelash and tear line meshes on a rest-relative skin expression."""
    from mathutils.kdtree import KDTree
    from mathutils import Vector
    import bpy

    rest = array(face.data.vertices, "co")
    if deltas.shape != (2, *rest.shape):
        raise ValueError("Topology mismatch")
    active = np.flatnonzero(np.max(np.linalg.norm(deltas, axis=2), axis=0) > 0.0002)
    tree = KDTree(len(active))
    for i in active:
        tree.insert(Vector(rest[i]), int(i))
    tree.balance()
    pb = rig.pose.bones[bone]
    M = (
        face.matrix_world.inverted()
        @ rig.matrix_world
        @ pb.bone.matrix_local
        @ pb.matrix.inverted()
        @ rig.matrix_world.inverted()
    )
    for obj in [face, *followers]:
        v = array(obj.data.vertices, "co")
        if not obj.data.shape_keys:
            obj.shape_key_add(name="Basis", from_mix=False)
        if obj == face:
            field = deltas
        else:
            mat = M @ obj.matrix_world
            pts = transform(mat, v)
            near, w = [], []
            for p in pts:
                matches = tree.find_n(Vector(p), 5)
                near.append([i for _, i, d in matches])
                w.append([1.0 / (d * d + 1.0e-6) for _, i, d in matches])
            wt = np.array(w)
            wt /= wt.sum(1)[:, None]
            field = (
                np.einsum("ij,kijh->kih", wt, deltas[:, np.array(near)])
                @ np.array(mat.inverted())[:3, :3].T
            )
        for i, values in enumerate(schedule):
            title = "Margin response " + str(i)
            k = obj.data.shape_keys.key_blocks.get(title) if replace else None
            if k is None:
                k = obj.shape_key_add(name=title, from_mix=False)
            k.data.foreach_set(
                "co", np.ascontiguousarray(v + field[i], dtype="f").ravel()
            )
            for f, strength in values:
                k.value = strength
                k.keyframe_insert("value", frame=f)
    bpy.context.view_layer.update()


def slide_closure(rest, edges, displacements, globes, *, iterations=32):
    """Regularize a transferred blink on the skin graph, then slide the inner lid on the globe.

    Each globe is an array of vertex indices. No smoothing across spatially
    adjacent but disconnected surfaces. Tangent correction at full closure
    keeps the original clearance rather than projecting skin onto a sphere.
    """
    p = np.asarray(rest, float)
    out = np.asarray(displacements, float).copy()
    if out.ndim != 3 or out.shape[1:] != p.shape or len(globes) != len(out):
        raise ValueError("Incompatible surface or closure fields")
    omit = np.zeros(len(p), bool)
    omit[np.concatenate(globes)] = True
    ed = np.asarray(edges, int)
    ed = ed[~omit[ed].any(axis=1)]
    out[:, omit] = 0
    for d in out:
        amp = np.linalg.norm(d, axis=1)
        if amp.max() < 1.0e-8:
            continue
        ids = np.flatnonzero(amp > amp.max() * 0.0008)
        orb = min(globes, key=lambda ix: np.linalg.norm(p[ix].mean(0) - p[ids].mean(0)))
        center = p[orb].mean(0)
        y = p[orb] - center
        offset = np.linalg.lstsq(
            np.c_[2 * y, np.ones(len(y))], (y * y).sum(1), rcond=None
        )[0]
        center += offset[:3]
        radius = np.median(np.linalg.norm(p[orb] - center, axis=1))
        inside = np.linalg.norm(p - center, axis=1) < radius * 1.87
        active = ed[inside[ed].all(1)]
        i, j = np.vstack((active, active[:, ::-1])).T
        length = np.linalg.norm(p[i] - p[j], axis=1)
        w = 1.0 / np.maximum(length, 0.42 * np.median(length))
        w /= np.bincount(i, weights=w, minlength=len(p))[i]
        idx = np.unique(i)
        q = d.copy()
        for _ in range(iterations):
            mean = np.column_stack(
                [
                    np.bincount(i, weights=w * q[j, k], minlength=len(p))[idx]
                    for k in range(3)
                ]
            )
            q[idx] = 0.68 * mean + 0.32 * q[idx]
        radial = p[idx] - center
        base = np.linalg.norm(radial, axis=1)[:, None]
        v = radial + q[idx]
        dist = np.maximum(1.0e-8, np.linalg.norm(v, axis=1)[:, None])
        influence = np.clip(1.0 - np.abs(base / radius - 1.0) / 0.28, 0.0, 1.0)
        # A linear shape key follows the chord, compensate at half activation.
        diff = (base - dist) + 0.21 * (q[idx] ** 2).sum(1, keepdims=True) / np.maximum(
            base, 1.0e-7
        )
        q[idx] += influence * diff * v / dist
        d[idx] = q[idx]
    return out


def resume_gaze(face, films, rig, bone, *, slot=1):
    """Recover existing, animated eye hooks without stacking a second bind."""
    from mathutils import Matrix, Vector

    me = face.data
    me.calc_loop_triangles()
    tr = array(me.loop_triangles, "vertices", 3, "i")
    ix = np.unique(tr[array(me.loop_triangles, "material_index", 1, "i")[:, 0] == slot])
    xyz = transform(
        rig.matrix_world.inverted() @ face.matrix_world, array(me.vertices, "co")
    )
    pb = rig.pose.bones[bone]
    back = pb.bone.matrix_local @ pb.matrix.inverted() @ rig.matrix_world.inverted()
    candidates = {o: back @ o.matrix_world for o in films}
    pairs = []
    shells = []
    for sign in [-1, 1]:
        hook = next(
            k
            for k in face.modifiers
            if k.type == "HOOK" and k.vertex_group == "Eye rotation " + str(sign)
        )
        pivot = hook.object
        origin = pivot.location.copy()
        shell = ix[xyz[ix, 0] * sign > 0]
        cap = min(
            candidates,
            key=lambda o: (
                (candidates[o] @ Vector(array(o.data.vertices, "co").mean(0))) - origin
            ).length,
        )
        inv = pivot.rotation_quaternion.inverted().to_matrix().to_4x4()
        rest = (
            Matrix.Translation(origin)
            @ inv
            @ Matrix.Translation(-origin)
            @ candidates.pop(cap)
        )
        axis = (
            rest @ Vector(array(cap.data.vertices, "co").mean(0)) - origin
        ).normalized()
        pairs.append((pivot, cap, rest, origin, axis))
        shells.append(shell)
    return pairs, shells


def fixation(origin, primary, threat, forward, attend, release, *, min_distance):
    """Use a shared binocular target, retaining vergence during a near flyby."""
    from mathutils import Vector

    base = (Vector(primary) - origin).normalized()
    cue = (Vector(threat) - origin).normalized()
    ray = (
        base.lerp(cue, float(attend))
        .normalized()
        .lerp(forward, float(release))
        .normalized()
    )
    depth = (1.0 - attend) * (Vector(primary) - origin).length + attend * (
        Vector(threat) - origin
    ).length
    return origin + ray * max(min_distance, depth)
