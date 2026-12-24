"""Refit layered sleeveless bindings to skinned shoulder triangles, in rig space."""

import numpy as np
from .surface_panels import grid
from .surface_patches import shell_topology


def _unit(v):
    return v / np.maximum(1e-12, np.linalg.norm(v, axis=-1, keepdims=True))


def _ease(q):
    q = np.clip(q, 0, 1)
    return q * q * (3 - 2 * q)


def _contact(p, faces, chart):
    """Intersect radial rays with skin in a cylindrical shoulder chart.

    Compute barycentrics in the actual triangle plane, avoiding angular
    interpolation error. Use the nearest outward crossing from inside.
    """
    x, a, h = chart.T
    si, co = np.sin(a), np.cos(a)
    ids = np.zeros((len(x), 3), int)
    weights = np.zeros_like(ids, float)
    best = np.full(len(x), np.inf)
    normal = np.zeros_like(p)
    v = p[faces]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    for column in faces.T:
        np.add.at(normal, column, n)
    normal = _unit(normal)
    angle = np.arctan2(v[:, :, 1], v[:, :, 2])
    ok = (
        (v[:, :, 0].min(1) <= x.max())
        & (v[:, :, 0].max(1) >= x.min())
        & (angle.min(1) <= a.max())
        & (angle.max(1) >= a.min())
        & (np.ptp(angle, axis=1) < np.pi)
    )
    for f, (A, B, C), ang in zip(faces[ok], v[ok], angle[ok]):
        j = np.flatnonzero(
            (x >= min(A[0], B[0], C[0]))
            & (x <= max(A[0], B[0], C[0]))
            & (a >= ang.min())
            & (a <= ang.max())
        )
        if not j.size:
            continue
        b, c = B - A, C - A
        bx = b[1] * co[j] - b[2] * si[j]
        cx = c[1] * co[j] - c[2] * si[j]
        ay = A[1] * co[j] - A[2] * si[j]
        dx = x[j] - A[0]
        det = b[0] * cx - c[0] * bx
        inv = np.divide(1.0, det, where=abs(det) > 1e-13, out=np.zeros_like(det))
        wb = (dx * cx + c[0] * ay) * inv
        wc = (-dx * bx - b[0] * ay) * inv
        w = np.c_[1 - wb - wc, wb, wc]
        yz = w @ p[f, 1:]
        r = yz[:, 0] * si[j] + yz[:, 1] * co[j]
        take = (w.min(1) >= -1e-7) & (inv != 0) & (r > 0.12) & (r < best[j])
        k = j[take]
        ids[k] = f
        weights[k] = w[take]
        best[k] = r[take]
    if not np.isfinite(best).all():
        raise ValueError(
            f"Open shoulder chart: {np.sum(~np.isfinite(best))} unbound samples"
        )
    offset = _unit(np.einsum("ij,ijk->ik", weights, normal[ids])) * h[:, None]
    A, B, C = p[ids].transpose(1, 0, 2)
    u = _unit(B - A)
    n = _unit(np.cross(u, C - A))
    frame = np.stack((u, np.cross(n, u), n), 1)
    return (
        ids,
        weights,
        np.einsum("ijk,ik->ij", frame, offset),
        np.einsum("ij,ijk->ik", weights, p[ids]) + offset,
    )


def fit(p, t, s, shoulders, *, skin=2, cloth=8, tape=0):
    """Return rest mesh, overlay, faces, slots, and triangle attachment fields.

    Assumes Z up, negative Y forward and a centered bilateral rest pose.
    Widths and tape positions are measured on the original garment.
    """
    p = np.asarray(p, float)
    anchor = np.mean(shoulders, axis=0)
    scale = np.ptp(shoulders, axis=0)[0] / 2
    if scale <= 0:
        raise ValueError("Distinct shoulder joints required")
    skin_faces = t[s == skin]
    skin_ids = np.unique(skin_faces)
    q = (p[skin_ids] - anchor) / scale
    crest = q[
        (abs(q[:, 0]) > 0.52)
        & (abs(q[:, 0]) < 0.76)
        & (abs(q[:, 1]) < 0.65)
        & (abs(q[:, 2]) < 0.65),
        2,
    ]
    anchor[2] += scale * (np.quantile(crest, 0.99) - 0.55)
    local = (p - anchor) / scale
    x, y, z = local.T
    angle = np.arctan2(y, z)
    radius = np.hypot(y, z)
    rest = p.copy()
    ranges = []
    for slot in (cloth, tape):
        ids = np.setdiff1d(np.unique(t[s == slot]), skin_ids)
        ids = ids[
            (abs(x[ids]) < 0.94) & (abs(angle[ids]) < 1.29) & (radius[ids] < 1.12)
        ]
        middle = ids[abs(angle[ids]) < 0.44]
        if not len(middle):
            raise ValueError("Missing shoulder fabric")
        ranges.append(np.quantile(abs(x[middle]), [0.02, 0.98]))
        rest[ids, 1:] = p[ids, 1:] - 0.22 * scale * _ease(
            (1.29 - abs(angle[ids])) / 0.29
        )[:, None] * _unit(local[ids, 1:])
    points = []
    tri = []
    material = []
    for side in (-1, 1):
        for layer, (lo, hi) in enumerate(ranges):
            d, f = grid(
                np.r_[-1, -0.965, -0.91, np.linspace(-0.82, 0.82, 13), 0.91, 0.965, 1],
                np.linspace(-1.34, 1.34, 81),
            )
            u, a = d[:, :2].T
            flare = _ease((abs(a) - 0.42) / 0.92)
            mid = (lo + hi) / 2
            width = (hi - lo) / 2
            center = mid + flare * (0.56 - mid)
            w = width if layer else width + flare * (0.22 - width)
            lateral = side * (center + w * u)
            base = 0.009 + 0.046 * _ease((abs(a) - 0.83) / 0.48)
            h = base + layer * 0.016
            relief = (
                0.005 * np.exp(-(((abs(u) - 0.91) / 0.045) ** 2)) - 0.003 * abs(u) ** 16
            )
            f, _ = shell_topology(f, len(u))
            tri.append((f if side > 0 else f[:, ::-1]) + sum(map(len, points)))
            material.append(np.full(len(f), layer, dtype=int))
            points.extend(
                (np.c_[lateral, a, h + 0.017 + relief], np.c_[lateral, a, h - 0.005])
            )
    ids, bary, offset, xyz = _contact(local, skin_faces, np.vstack(points))
    return (
        rest,
        anchor + xyz * scale,
        np.vstack(tri),
        np.concatenate(material),
        ids,
        bary,
        offset * scale,
    )


def install(body, rig, *, skin=2, cloth=8, tape=0):
    """Install one live shoulder object. Do this before merging the neck seam."""
    import bpy
    from .dressed_detail import array
    from .wardrobe_balance import bind_coordinates, transform, rest_change
    from .pile_binding import attach_triangles

    mesh = body.data
    mesh.calc_loop_triangles()
    t = array(mesh.loop_triangles, "vertices", 3, "i")
    s = array(mesh.loop_triangles, "material_index", 1, "i").ravel()
    p = transform(
        rig.matrix_world.inverted() @ body.matrix_world, bind_coordinates(mesh)
    )
    shoulders = np.array(
        [rig.data.bones["DEF-shoulder." + side].tail_local[:] for side in "RL"]
    )
    rest, xyz, f, slots, ids, bary, offset = fit(
        p, t, s, shoulders, skin=skin, cloth=cloth, tape=tape
    )
    m = bpy.data.meshes.new("Shoulder binding")
    m.from_pydata(xyz.tolist(), [], f.tolist())
    for slot in (cloth, tape):
        m.materials.append(mesh.materials[slot])
    m.polygons.foreach_set("material_index", np.ascontiguousarray(slots, "i"))
    m.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    for j in range(3):
        m.attributes.new("index" + str(j), "INT", "POINT").data.foreach_set(
            "value", np.ascontiguousarray(ids[:, j], "i")
        )
    for key, values in [("bary", bary), ("offsets", offset)]:
        m.attributes.new(key, "FLOAT_VECTOR", "POINT").data.foreach_set(
            "vector", np.ascontiguousarray(values, "f").ravel()
        )
    m.update()
    obj = bpy.data.objects.new(body.name + " | Shoulder binding", m)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = rig
    attach_triangles(obj, body)
    rest_change(body, rig, lambda _: rest)
    return obj
