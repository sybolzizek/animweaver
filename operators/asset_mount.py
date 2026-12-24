"""Blender helpers: fit decorative skins, rails and sockets in a mesh's local frame."""

import numpy as np
from .freeform import loft
from .asset_structure import solid, turn


def bounds(obj):
    p = np.asarray(obj.bound_box, float)
    size = np.ptp(p, axis=0)
    if np.any(size <= 0):
        raise ValueError("expected a volume")
    return p.mean(0), size


def section(
    obj,
    name,
    material,
    *,
    axis=2,
    span=(-0.5, 0.5),
    ends=(1, 1),
    roundness=0.24,
    open_top=False,
    wall=0.003,
):
    c, d = bounds(obj)
    if not 0 < roundness <= 1 or min(ends) <= 0 or span[0] >= span[1] or wall <= 0:
        raise ValueError("invalid profile")
    angle = np.arange(40) * np.pi / 20
    circle = np.c_[np.cos(angle), np.sin(angle)]
    ring = np.sign(circle) * abs(circle) ** roundness
    rings = []
    for t, w in zip(span, ends, strict=True):
        rings.append(
            c
            + np.roll(np.c_[ring * w / 2, np.full(len(angle), t)], axis + 1, axis=1) * d
        )
    p, f = loft(rings, cap=True)
    if open_top:
        f.pop()
    o = solid(name, p.tolist(), f, material, parent=obj)
    if open_top:
        mod = o.modifiers.new("Lining", "SOLIDIFY")
        mod.thickness = wall
    bevel = o.modifiers.new("Bound edge", "BEVEL")
    bevel.width = min(wall * 0.4, min(d) * 0.05)
    bevel.segments = 3
    o.modifiers.new("Normals", "WEIGHTED_NORMAL")
    return o


def relief(obj, name, mat, *, face, uv, width, height, depth, radius=0.001, angle=0):
    """Attach a rounded rectangular detail in normalized face coordinates."""
    import bpy
    from mathutils import Vector

    c, d = bounds(obj)
    axis = abs(face) - 1
    i, j = [k for k in range(3) if k != axis]
    pos = c.copy()
    pos[axis] += np.sign(face) * (d[axis] + depth * 0.65) / 2
    pos[i] += uv[0] * d[i]
    pos[j] += uv[1] * d[j]
    size = d.copy()
    size[i] *= width
    size[j] *= height
    size[axis] = depth
    if min(size) <= 0:
        raise ValueError("invalid relief")
    mesh = bpy.data.meshes.new(name)
    import bmesh

    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    bmesh.ops.scale(bm, vec=Vector(size), verts=list(bm.verts))
    bm.to_mesh(mesh)
    bm.free()
    o = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(o)
    o.parent = obj
    o.location = pos
    o.rotation_euler[axis] = angle
    mesh.materials.append(mat)
    m = o.modifiers.new("Radius", "BEVEL")
    m.width = min(radius, min(size) * 0.45)
    m.segments = 3
    o.modifiers.new("Normals", "WEIGHTED_NORMAL")
    return o


def bezel(obj, name, mat, *, face, uv=(0, 0), fraction=0.4, inner=0.6, depth=0.003):
    from mathutils import Vector

    c, d = bounds(obj)
    axis = abs(face) - 1
    side = [k for k in range(3) if k != axis]
    normal = np.eye(3)[axis] * np.sign(face)
    center = c + normal * d * 0.5
    center[side] += d[side] * uv
    r = min(d[side]) * fraction
    a = max(r * inner, 1e-6)
    o = turn(
        name,
        [
            (a, -depth * 0.2),
            (r, -depth * 0.2),
            (r, depth * 0.72),
            (0.93 * r, depth),
            (a, depth),
        ],
        mat,
        segments=32,
        parent=obj,
    )
    o.location = center
    o.rotation_euler = Vector(normal).to_track_quat("Z", "Y").to_euler()
    return o


def seam_response(panel, trim, *, width, depth):
    """Sample existing trim in world space and add a bounded rest-space seam relief key."""
    from mathutils.kdtree import KDTree

    if width <= 0 or depth <= 0 or depth > width / 2:
        raise ValueError("invalid seam scale")
    sources = [(o.matrix_world, v.co) for o in trim for v in o.data.vertices]
    if not sources:
        raise ValueError("empty trim")
    tree = KDTree(len(sources))
    for i, (m, v) in enumerate(sources):
        tree.insert(m @ v, i)
    tree.balance()
    me = panel.data
    if not me.shape_keys:
        panel.shape_key_add(name="Basis")
    key = panel.shape_key_add(name="Seam pressure", from_mix=False)
    p = np.array([v.co[:] for v in me.shape_keys.reference_key.data])
    n = np.array([v.normal[:] for v in me.vertices])
    dist = np.array([tree.find(panel.matrix_world @ v.co)[2] for v in me.vertices])
    t = dist / width
    relief = depth * (
        0.46 * np.exp(-(((t - 1.25) / 0.56) ** 2)) - np.exp(-((t / 0.55) ** 2))
    )
    scale = np.linalg.norm(n @ np.asarray(panel.matrix_world)[:3, :3].T, axis=1)
    key.data.foreach_set(
        "co",
        np.ascontiguousarray(
            p + n * (relief / np.maximum(scale, 1e-7))[:, None], "f"
        ).ravel(),
    )
    key.value = 1.0
    return int(np.sum(abs(relief) > depth * 0.1))
