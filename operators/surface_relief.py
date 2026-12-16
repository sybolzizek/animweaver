"""Signed world-space material relief, preserving mesh indices."""

import numpy as np


def displace(
    points,
    triangles,
    *,
    loss=0,
    gain=0,
    direction=None,
    mask=1,
    limit=None,
    min_ratio=0.05,
):
    """Distances in world units. Backtrack locally to keep projected triangle areas positive."""
    p = np.asarray(points, float)
    f = np.asarray(triangles)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not np.isfinite(p).all()
        or f.ndim != 2
        or f.shape[1] != 3
        or not len(f)
        or f.dtype.kind not in "iu"
        or f.min() < 0
        or f.max() >= len(p)
        or not 0 < min_ratio <= 1
    ):
        raise ValueError("invalid mesh or area threshold")

    def field(x):
        a = np.broadcast_to(np.asarray(x, float), (len(p),))
        if not np.isfinite(a).all() or (a < 0).any():
            raise ValueError("expected finite nonnegative values")
        return a

    w = field(mask)
    if (w > 1).any():
        raise ValueError("mask outside [0,1]")
    delta = (field(gain) - field(loss)) * w
    requested = delta.copy()
    if limit is not None:
        cap = field(limit)
        delta = np.clip(delta, -cap, cap)

    def cross(q):
        a, b, c = q[f].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    ref = cross(p)
    area = (ref * ref).sum(1)
    if (area == 0).any():
        raise ValueError("degenerate faces")
    if direction is None:
        d = np.zeros_like(p)
        for i in range(3):
            np.add.at(d, f[:, i], ref)
    else:
        d = np.broadcast_to(np.asarray(direction, float), p.shape)
    norm = np.linalg.norm(d, axis=1)
    if not np.isfinite(norm).all() or (norm == 0).any():
        raise ValueError("undefined direction")
    d = d / norm[:, None]
    for _ in range(32):
        q = p + d * delta[:, None]
        bad = (cross(q) * ref).sum(1) < min_ratio * area
        if not bad.any():
            return q, dict(offset=delta, limited=np.abs(requested - delta))
        delta[np.unique(f[bad])] *= 0.5
    raise ValueError("could not preserve projected area")


def shape(obj, name="Relief", **options):
    """Append a relative shape key to an unmodified static Blender mesh."""
    from .surface_fields import snapshot

    if (
        obj.type != "MESH"
        or obj.data.users != 1
        or obj.modifiers
        or obj.data.shape_keys
        or obj.mode != "OBJECT"
    ):
        raise ValueError("use an independent resolved mesh in object mode")
    p, f = snapshot(obj)
    q, fields = displace(p, f, **options)
    mat = np.array(obj.matrix_world)
    local = (q - mat[:3, 3]) @ np.linalg.inv(mat[:3, :3]).T
    obj.shape_key_add(name="Basis", from_mix=False)
    key = obj.shape_key_add(name=name, from_mix=False)
    key.data.foreach_set("co", local.astype("f").ravel())
    key.value = 1
    obj.data.update()
    return key, fields
