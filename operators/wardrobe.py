"""Portable, pre-sewn cloth. No actor names, skinning or sampled body data in the cut."""

import numpy as np
from .tailoring import Pattern
from .pattern_cut import transfer_uv


def save_cut(path, pattern, sockets):
    """Save a fitted cut with sparse fastenings in pre-weld panel indices."""
    arrays = {"version": np.asarray(1), "pieces": np.array(list(pattern.parts))}
    for i, (ids, xy, p, f, _) in enumerate(pattern.parts.values()):
        arrays[f"flat{i}"] = xy[:, :2].reshape(*ids.shape, 2)
        arrays[f"fit{i}"] = p.reshape(*ids.shape, 3)
        arrays[f"flip{i}"] = np.asarray(f[0, 0] != ids[0, 0])
    arrays["seams"] = pattern.arrays()[3]
    arrays["names"] = np.asarray(list(sockets), str)
    for i, indices in enumerate(sockets.values()):
        ids = np.asarray(indices).ravel()
        if (
            not ids.size
            or ids.dtype.kind not in "iu"
            or ids.min() < 0
            or ids.max() >= pattern.count
        ):
            raise ValueError("Invalid fastening")
        arrays[f"socket{i}"] = ids
    np.savez_compressed(path, **arrays)


def load_cut(path):
    with np.load(path, allow_pickle=False) as z:
        if z["version"].item() != 1:
            raise ValueError("Unknown cut version")
        p = Pattern()
        for i, key in enumerate(z["pieces"]):
            p.panel(str(key), z[f"flat{i}"], z[f"fit{i}"], bool(z[f"flip{i}"]))
        if len(z["seams"]):
            p.sew(*z["seams"].T)
        return p, {str(k): z[f"socket{i}"] for i, k in enumerate(z["names"])}


def relative_tracks(tracks):
    """Map Body.transforms columns or surface_socket frames to the fitted first pose."""
    result = {}
    frames = None
    for name, values in tracks.items():
        m = np.asarray(values, float)
        if (
            m.ndim != 3
            or m.shape[1:] != (4, 4)
            or not len(m)
            or (frames is not None and len(m) != frames)
            or not np.isfinite(m).all()
            or not np.allclose(m[:, 3], [0, 0, 0, 1])
        ):
            raise ValueError("Expected absolute socket transforms")
        frames = len(m)
        try:
            result[name] = m @ np.linalg.inv(m[0])
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"Singular fitting transform for {name}") from exc
    return result


def fasten(pattern, sockets, frames, tracks):
    """Socket transforms are relative to the fitting pose. Leave every free sample constant.
    No per-vertex animated guide is required or accepted for the rest of the fabric.
    """
    if not isinstance(frames, int) or frames < 2:
        raise ValueError("Need at least two frames")
    rest, f, index = pattern.join(pattern.arrays()[1])
    if any(len(set(row)) < 3 for row in f):
        raise ValueError("Collapsed seam")
    w = np.zeros(len(rest))
    x = np.repeat(rest[None], frames, axis=0)
    for name, indices in sockets.items():
        if name not in tracks:
            raise ValueError(f"Missing fastening {name}")
        m = np.asarray(tracks[name])
        if (
            m.shape != (frames, 4, 4)
            or not np.isfinite(m).all()
            or not np.allclose(m[0], np.eye(4), atol=1.0e-6)
            or not np.allclose(m[:, 3], [0, 0, 0, 1], atol=1.0e-6)
        ):
            raise ValueError("Expected relative transforms starting at identity")
        ids = np.asarray(indices).ravel()
        if (
            not ids.size
            or ids.dtype.kind not in "iu"
            or ids.min() < 0
            or ids.max() >= len(index)
        ):
            raise ValueError("Invalid fastening")
        which = np.unique(index[ids])
        if w[which].any():
            raise ValueError("Competing fastenings at welded vertex")
        x[:, which] = (
            np.einsum("tij,vj->tvi", m[:, :3, :3], rest[which]) + m[:, None, :3, 3]
        )
        w[which] = 1
    return x, w, f, index


def dress(path, tracks, frames, colliders, **material):
    """Weld first. Blender's spring lengths come from the assembled fitting pose.
    Use the original, separate flat charts for physical-scale textile coordinates.
    """
    from .native_drape import simulate

    p, anchors = load_cut(path)
    x, w, f, index = fasten(p, anchors, frames, tracks)
    y = simulate(x, f, w, colliders, **material)
    return dict(
        xyz=y,
        faces=f,
        uv=transfer_uv(p),
        fixed=np.flatnonzero(w),
        **{f"grid_{k}": index[v[0]] for k, v in p.parts.items()},
    )


def obstacle(name, xyz, faces, first=1):
    """Build an unrigged world-space collider in a separate fitting scene."""
    import bpy
    from .guided_cloth import capture

    a = np.asarray(xyz)
    f = np.asarray(faces)
    if (
        a.ndim != 3
        or a.shape[-1] != 3
        or not len(a)
        or not np.isfinite(a).all()
        or f.ndim != 2
        or f.shape[1] < 3
        or not f.size
        or f.dtype.kind not in "iu"
        or f.min() < 0
        or f.max() >= a.shape[1]
    ):
        raise ValueError("Bad collision cache")
    me = bpy.data.meshes.new(name)
    me.from_pydata(a[0].tolist(), [], f.tolist())
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.hide_render = True
    ob.display_type = "WIRE"
    if len(a) > 1:
        capture(ob, a, first)
    return ob


def finish(cache, *, stretch=0.12, passes=10, contact=None, temporal=0.18):
    """Relax outlier edges in material space, without any actor-space shape target.
    Optional contact(frame, points) must return world points. Pins win on conflict.
    """
    from .native_drape import relax_contact

    a = np.asarray(cache["xyz"])
    if a.ndim != 3 or a.shape[2] != 3 or len(a) < 2 or not 0 <= temporal <= 0.5:
        raise ValueError("Bad cache or filter")
    mask = np.zeros(a.shape[1], bool)
    mask[cache["fixed"]] = True
    b = a.astype(float)
    b[1:-1, ~mask] += temporal * (a[:-2, ~mask] + a[2:, ~mask] - 2 * a[1:-1, ~mask])
    stats = []
    for i in range(1, len(a)):

        def project(p, frame=i):
            return p if contact is None else contact(frame, p)

        b[i], r = relax_contact(
            b[i],
            a[0],
            cache["faces"],
            project,
            pins=mask,
            stretch=stretch,
            passes=passes,
        )
        stats.append(r)
    return dict(cache, xyz=b.astype("f")), stats


def surface_socket(cache, piece, row, column, *, span=1, offset=0.0):
    """Return a right-handed moving frame on a solved chart. Offsets follow face winding.
    The centre follows material coordinates. A wider tangent stencil damps small folds.
    """
    from .sewn_motion import sample_grid

    ids = cache["grid_" + piece]
    a = np.asarray(cache["xyz"])[:, ids]
    if (
        not np.isfinite([row, column, span, offset]).all()
        or not 0 <= row <= 1
        or not 0 <= column <= 1
        or span <= 0
        or min(ids.shape) < 2
    ):
        raise ValueError("Bad chart coordinates")

    def at(r, c):
        return sample_grid(a, np.asarray(r), np.asarray(c), False)

    def unit(x):
        n = np.linalg.norm(x, axis=-1, keepdims=True)
        if (n < 1.0e-9).any() or not np.isfinite(n).all():
            raise ValueError("Collapsed cloth attachment")
        return x / n

    dr = span / (ids.shape[0] - 1)
    dc = span / (ids.shape[1] - 1)
    right = unit(at(row, column + dc) - at(row, column - dc))
    down = at(row + dr, column) - at(row - dr, column)
    normal = unit(np.cross(down, right))
    corner = ids[:2, :2].ravel()[[0, 2, 3, 1]]
    faces = cache["faces"]
    if not np.any(np.all(faces == corner, axis=1)):
        if not np.any(np.all(faces == corner[::-1], axis=1)):
            raise ValueError("Chart winding unavailable")
        normal = -normal
    out = np.repeat(np.eye(4)[None], len(a), 0)
    out[:, :3, 0] = right
    out[:, :3, 1] = np.cross(normal, right)
    out[:, :3, 2] = normal
    out[:, :3, 3] = at(row, column) + offset * normal
    return out


def edit_cut(path, name):
    """Open a fitted cut as ordinary Blender mesh islands with metric UVs and socket groups."""
    import bpy
    import json

    p, bindings = load_cut(path)
    xy, fit, faces, edges, _ = p.arrays()
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(fit.tolist(), [], faces.tolist())
    mesh.update()
    mesh.uv_layers.new(name="Pattern").data.foreach_set(
        "uv", xy[faces, :2].astype("f").ravel()
    )
    ob = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(ob)
    ob["charts"] = json.dumps(
        [
            (str(k), v[0].shape, bool(v[3][0, 0] != v[0][0, 0]))
            for k, v in p.parts.items()
        ]
    )
    ob["pairs"] = json.dumps(edges.tolist())
    for key, ids in bindings.items():
        group = ob.vertex_groups.new(name=key)
        group.add(np.unique(ids).tolist(), 1.0, "REPLACE")
    return ob


def export_cut(ob, path):
    """Read the edited base cage. Preserve topology and one chart UV per panel vertex."""
    import json

    if ob.mode != "OBJECT":
        raise ValueError("Exit Edit Mode before exporting")
    if not np.allclose(np.array(ob.matrix_world), np.eye(4), atol=1e-6):
        raise ValueError("Apply transforms before exporting a world-space fit")
    me = ob.data
    charts = json.loads(ob["charts"])
    n = sum(m * k for _, (m, k), _ in charts)
    if n != len(me.vertices) or any(len(face.vertices) != 4 for face in me.polygons):
        raise ValueError("Panel topology changed")
    loop = np.array([a.vertex_index for a in me.loops])
    uv = np.array([a.uv[:] for a in me.uv_layers["Pattern"].data])
    points = np.array([a.co[:] for a in me.vertices])
    flat = np.zeros((n, 2))
    flat[loop] = uv
    if not np.allclose(flat[loop], uv, atol=1e-6, rtol=0):
        raise ValueError("UV split inside a panel")
    p = Pattern()
    for key, (m, k), flip in charts:
        sl = slice(p.count, p.count + m * k)
        p.panel(key, flat[sl].reshape(m, k, 2), points[sl].reshape(m, k, 3), flip)
    if not np.array_equal(loop, p.arrays()[2].ravel()):
        raise ValueError("Panel order or topology changed")
    edges = np.asarray(json.loads(ob["pairs"]), int)
    if edges.size:
        p.sew(*edges.T)
    sockets = {g.name: [] for g in ob.vertex_groups}
    for v in me.vertices:
        for g in v.groups:
            if g.weight > 0:
                sockets[ob.vertex_groups[g.group].name].append(v.index)
    save_cut(path, p, sockets)


def bind_surface(x, body, k=28, *, variance=0.0016):
    """Local rigid transport. Blender can run this without SciPy."""
    if k < 3 or len(body) < 3 or variance <= 0:
        raise ValueError("Need a nondegenerate neighborhood")
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        from mathutils.kdtree import KDTree

        tree = KDTree(len(body))
        for i, p in enumerate(body):
            tree.insert(p, i)
        tree.balance()
        idx = np.array(
            [[i for _, i, _ in tree.find_n(point, min(k, len(body)))] for point in x]
        )
        d = np.linalg.norm(body[idx] - x[:, None], axis=-1)
    else:
        d, idx = cKDTree(body).query(x, k=min(k, len(body)))
    w = np.exp(-(d * d - d[:, :1] ** 2) / variance)
    w /= w.sum(1, keepdims=True)
    a = body[idx]
    base = np.einsum("ij,ijk->ik", w, a)
    cov = (a - base[:, None]) * w[:, :, None]

    def apply(p, surface=None):
        b = p[idx]
        mean = np.einsum("ij,ijk->ik", w, b)
        u, _, v = np.linalg.svd(np.swapaxes(b, 1, 2) @ cov)
        u[:, :, 2] *= np.linalg.det(u @ v)[:, None]
        target = mean + np.einsum("ijk,ik->ij", u @ v, x - base)
        if surface is None:
            return target
        n = np.einsum("ij,ijk->ik", w, surface[idx])
        return (
            target,
            mean,
            n / np.maximum(1e-10, np.linalg.norm(n, axis=-1, keepdims=True)),
        )

    return apply


def sliding_anchors(
    guides,
    weights,
    region,
    surface,
    triangles,
    *,
    strength=0.65,
    clearance=0.008,
    neighbors=16,
):
    """Add sparse moving skin attachments to a welded native cloth guide.
    Preserve explicit fastenings. Match on bind pose only; limit normal offset
    to the external side. Blender pin weights determine tangential slip.
    """

    from .worn_surface import normals

    if not 0 < strength <= 1 or clearance < 0 or len(guides) != len(surface):
        raise ValueError("Invalid anchor parameters")
    ids = np.unique(region)
    ids = ids[weights[ids] == 0]
    if not len(ids):
        return
    rest = np.asarray(surface[0])
    track = bind_surface(guides[0, ids].copy(), rest, k=neighbors, variance=0.0007)
    for j, posed in enumerate(surface):
        target, center, n = track(posed, normals(posed, triangles))
        guides[j, ids] = (
            target
            + np.maximum(
                0, clearance - np.sum((target - center) * n, axis=1, keepdims=True)
            )
            * n
        )
    weights[ids] = strength
