"""Solve ordered deformation bases against orthographic landmark residuals."""
import numpy as np


def fit_layers(cameras, offsets, weights, bases, damping=1., limit=2.):
    """Bases are (landmarks, xyz, controls), in rest space. Weights per view/point/axis."""
    a = np.asarray(cameras, float)[:, :2, :3]
    r = np.asarray(offsets, float).copy()
    w = np.broadcast_to(np.asarray(weights, float), r.shape)
    if r.shape != (len(a), r.shape[1], 2) or np.any(w < 0) or damping <= 0:
        raise ValueError("invalid observations or regularization")
    keep = (w > 0) & np.isfinite(r)
    result = []
    for basis in bases:
        design = np.einsum("vij,njk->vnik", a, basis)
        m = design[keep]
        y = r[keep]
        x = np.zeros(m.shape[1])
        for _ in range(6):
            # Robust reprojection, downweight inconsistent views.
            wt = w[keep] / np.hypot(1., (m @ x - y) / limit)
            x = np.linalg.solve((m.T * wt) @ m + damping * np.eye(len(x)), m.T @ (wt*y))
        result.append(x)
        r -= design @ x
    return result, r


def follow(field, membership, group_motion):
    """Blend a shared translation into a field, normalizing overlapping groups."""
    w = np.asarray(membership, float)
    if np.any(w < 0):
        raise ValueError("negative membership")
    total = w.sum(axis=1, keepdims=True)
    return field * np.maximum(0., 1.-total) + w @ group_motion / np.maximum(1., total)
