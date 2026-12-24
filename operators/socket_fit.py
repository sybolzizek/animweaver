"""Tuck a scanned neck flare inside a socket without changing facial shape keys."""

import numpy as np


def tuck(points, *, start, end, center, radii, extension):
    if end >= start or min(radii) <= 0 or extension < 0:
        raise ValueError("Invalid socket")
    q = np.array(points, float, copy=True)
    x = q[:, :2] - center
    length = np.linalg.norm(x / np.asarray(radii), axis=1)
    t = np.clip((start - q[:, 2]) / (start - end), 0, 1)
    w = t * t * (3 - 2 * t)
    q[:, :2] -= x * (w * (1 - 1 / np.maximum(1, length)))[:, None]
    q[:, 2] -= w * extension
    return q


def fit_keys(mesh, **kwargs):
    keys = list(mesh.shape_keys.key_blocks) if mesh.shape_keys else []
    p = np.empty((len(mesh.vertices), 3), "f")
    source = keys[0].data if keys else mesh.vertices
    source.foreach_get("co", p.ravel())
    shift = (tuck(p, **kwargs) - p).astype("f")
    for block in [k.data for k in keys] + [mesh.vertices]:
        block.foreach_get("co", p.ravel())
        block.foreach_set("co", (p + shift).ravel())
    mesh.update()
