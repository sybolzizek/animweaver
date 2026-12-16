"""Construct trimmed laminated parts on a parametric surface."""

import numpy as np
from .surface_patches import cut, skin
from .surface_relief import displace


def grid(u, v):
    u, v = map(lambda x: np.asarray(x, float), (u, v))
    if any(
        x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or (np.diff(x) <= 0).any()
        for x in (u, v)
    ):
        raise ValueError("expected increasing coordinate arrays")
    a, b = np.meshgrid(u, v)
    n = len(u)
    i = np.arange(a.size).reshape(a.shape)[:-1, :-1].ravel()
    return np.c_[a.ravel(), b.ravel(), np.zeros(a.size)], np.vstack(
        (np.c_[i, i + 1, i + n], np.c_[i + 1, i + n + 1, i + n])
    )


def panels(u, v, surface, *, thickness, trim=None, relief=None, reverse=False):
    """surface(u,v,height) maps columns to XYZ rows. Height zero is the backing.
    trim>=0 defines islands. reverse when increasing height opposes du cross dv.
    Yields vertices, faces, face groups and UV per vertex. No collision solver.
    """
    p, f = grid(u, v)
    mask = np.ones(len(p)) if trim is None else trim(p[:, 0], p[:, 1])
    for patch in cut(p, f, mask):
        q = patch.points
        verts, faces, groups = skin(q, patch.faces, thickness)
        if relief is not None:
            heights = np.broadcast_to(relief(q[:, 0], q[:, 1]), (len(q),))
            if (heights <= -thickness).any():
                raise ValueError("relief breaches backing")
            verts, _ = displace(
                verts,
                faces,
                gain=np.r_[np.maximum(heights, 0), np.zeros(len(q))],
                loss=np.r_[np.maximum(-heights, 0), np.zeros(len(q))],
                direction=(0, 0, 1),
            )
        xyz = np.asarray(surface(*verts.T), float)
        if xyz.shape != verts.shape or not np.isfinite(xyz).all():
            raise ValueError("invalid mapped coordinates")
        if reverse:
            faces = faces[:, ::-1]
        a, b, c = xyz[faces].transpose(1, 0, 2)
        if (np.linalg.norm(np.cross(b - a, c - a), axis=1) == 0).any():
            raise ValueError("collapsed chart")
        yield xyz, faces, groups, verts[:, :2]
