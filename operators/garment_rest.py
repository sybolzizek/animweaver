"""Shared rest-space edits for skinned meshes and their corrective keys."""

import numpy as np
from .garment_grain import _read as array


def transform(m, p):
    m = np.asarray(m)
    return p @ m[:3, :3].T + m[:3, 3]


def bind_coordinates(mesh):
    """A keyed mesh can have stale raw vertices after import or editing."""
    ref = mesh.shape_keys.reference_key if mesh.shape_keys else None
    return array(ref.data if ref else mesh.vertices, "co")


def rest_change(obj, rig, warp, *, detail_gain=1.0):
    """Apply a fit in rig coordinates. Retain UVs, skin weights and shape deltas."""
    mesh = obj.data
    if mesh.users > 1:
        mesh = obj.data = mesh.copy()
    m = rig.matrix_world.inverted() @ obj.matrix_world
    old = bind_coordinates(mesh)
    p = transform(m, old)
    dest = transform(m.inverted(), warp(p))
    if dest.shape != old.shape or not np.isfinite(dest).all():
        raise ValueError("Invalid fit field")
    if mesh.shape_keys:
        for key in mesh.shape_keys.key_blocks:
            delta = array(key.data, "co") - old
            key.data.foreach_set(
                "co",
                np.ascontiguousarray(
                    dest
                    + delta
                    * (detail_gain if key != mesh.shape_keys.reference_key else 1),
                    "f",
                ).ravel(),
            )
    mesh.vertices.foreach_set("co", np.ascontiguousarray(dest, "f").ravel())
    mesh.update()
    return np.linalg.norm(dest - old, axis=1).max()
