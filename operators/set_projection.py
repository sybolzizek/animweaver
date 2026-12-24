"""Bind world-aligned stone and angular sky margins without changing camera or blocking."""

import numpy as np
from mathutils import Matrix
from . import relief_blender as rb


def positions(mesh):
    xyz = np.empty(3 * len(mesh.vertices), "f")
    mesh.vertices.foreach_get("co", xyz)
    return xyz.reshape(-1, 3)


def register_box_axes(obj):
    """Resolve the differing spaces of world-position maps and local box normals.

    Use for static local meshes with rotation and translation only. UVs, normals,
    bevel widths and positions are preserved. A linked or animated instance
    must keep its transform, so reject it rather than silently baking a pose.
    """
    if (
        obj.type != "MESH"
        or obj.parent
        or obj.animation_data
        or obj.constraints
        or obj.library
        or obj.data.library
        or obj.data.shape_keys
    ):
        raise ValueError("expected an unparented static local mesh")
    mat = obj.matrix_world.copy()
    rotation = mat.to_3x3()
    rot = np.array(rotation)
    if (
        not np.allclose(rot.T @ rot, np.eye(3), atol=1.0e-6)
        or rotation.determinant() < 0
    ):
        raise ValueError("world projection requires a proper rigid frame")
    if np.allclose(rot, np.eye(3), atol=1.0e-7):
        return 0.0
    before = positions(obj.data).astype(float) @ rot.T
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    obj.data.transform(rotation.to_4x4())
    obj.data.update()
    obj.matrix_world = Matrix.Translation(mat.translation)
    return float(np.max(np.linalg.norm(before - positions(obj.data), axis=1)))


def sky_margin(objects, col, *, angle, source_fraction=0.11):
    """Continue the upper boundary of rb.horizon and its instances.

    Use only when the upper UV strip is unobstructed sky. Fold the source UVs
    back from v=1. The strip inherits the measured rim and shares its shader.
    """
    originals = list(objects)
    if not originals or not 0 < source_fraction < 0.5:
        raise ValueError("need an unobstructed source sky band")
    me = originals[0].data
    if any(o.data != me for o in originals) or not me.uv_layers.active:
        raise ValueError("pass one group of horizon instances")
    uv = np.empty(2 * len(me.loops), "f")
    me.uv_layers.active.data.foreach_get("uv", uv)
    ids = np.empty(len(me.loops), "i")
    me.loops.foreach_get("vertex_index", ids)
    tex = np.empty((len(me.vertices), 2), "f")
    tex[ids] = uv.reshape(-1, 2)
    rim = np.flatnonzero(tex[:, 1] > 0.999999)
    rim = rim[np.argsort(tex[rim, 0])]
    if len(rim) < 3 or np.any(np.diff(tex[rim, 0]) <= 0):
        raise ValueError("need the ordered upper edge of a registered horizon")
    edge = positions(me)[rim].astype(float)
    radii = np.linalg.norm(edge, axis=1)
    az = np.arctan2(edge[:, 1], edge[:, 0])
    theta = np.arctan2(edge[:, 2], np.linalg.norm(edge[:, :2], axis=1))
    if not 0 < angle < np.pi / 2 or not np.all(radii > 0) or np.ptp(theta) > 0.001:
        raise ValueError("expected a valid sky angle and level upper rim")
    if theta.min() >= angle:
        return []
    if angle <= theta.max():
        angle = theta.max() + 1.0e-4
    n = max(2, int(np.ceil((angle - theta.min()) / 0.015)))
    t = np.linspace(0, 1, n + 1)[:, None]
    elev = theta + (angle - theta) * t
    xyz = np.stack(
        [np.cos(elev) * np.cos(az), np.cos(elev) * np.sin(az), np.sin(elev)], axis=2
    )
    xyz *= radii[None, :, None]
    xyz[0] = edge
    w = len(edge)
    idx = np.arange(n * w).reshape(n, w)[:, :-1].ravel()
    f = np.vstack([np.c_[idx, idx + 1, idx + w], np.c_[idx + 1, idx + w + 1, idx + w]])
    u, v = np.broadcast_arrays(tex[rim, 0], 1 - t * source_fraction)
    patch = rb.triangles(
        "Upper sky return",
        xyz.reshape(-1, 3),
        f,
        np.stack((u, v), axis=2).reshape(-1, 2),
        me.materials[0],
    )
    out = []
    for original in originals:
        obj = original.copy()
        obj.data = patch
        obj.name = "Upper sky return"
        col.objects.link(obj)
        out.append(obj)
    return out


def frame_elevation(scene, *, overscan=0.015):
    """Highest ray on the horizontal top edge of a perspective gate."""
    camera = scene.camera
    if camera.data.type != "PERSP":
        raise ValueError("expected a perspective camera")
    top = sorted(camera.data.view_frame(scene=scene), key=lambda v: v.y)[-2:]
    a, b = [np.asarray(camera.matrix_world.to_quaternion() @ v) for v in top]
    rays = a + np.linspace(0.0, 1.0, 65)[:, None] * (b - a)
    return float(
        max(np.arctan2(rays[:, 2], np.linalg.norm(rays[:, :2], axis=1))) + overscan
    )
