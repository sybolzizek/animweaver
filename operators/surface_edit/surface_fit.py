"""Scale-independent differential surface fitting with explicit volume guards.

Geometry and correspondences are supplied by the caller. No facial identity,
hidden anatomy or image depth is inferred by this solver.
"""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu


def fit_surface(
    vertices,
    edges,
    indices,
    targets,
    *,
    pins=(),
    tension=0.05,
    min_edge_ratio=0.35,
    max_edge_ratio=2.5,
    thickness_pairs=(),
    min_thickness_ratio=0.8,
):
    p = np.asarray(vertices, dtype=float)
    e = np.asarray(edges, dtype=int)
    ids = np.asarray(indices, dtype=int)
    goals = np.asarray(targets, dtype=float)
    pins = np.asarray(pins, dtype=int)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() or len(p) < 2:
        raise ValueError("Vertices require finite Nx3 positions")
    if (
        e.ndim != 2
        or e.shape[1] != 2
        or len(e) == 0
        or np.any(e < 0)
        or np.any(e >= len(p))
        or np.any(e[:, 0] == e[:, 1])
    ):
        raise ValueError("Edges require distinct in-range vertex pairs")
    if (
        ids.ndim != 1
        or len(ids) == 0
        or goals.shape != (len(ids), 3)
        or not np.isfinite(goals).all()
    ):
        raise ValueError("Controls require corresponding finite positions")
    fixed = np.r_[ids, pins]
    if (
        np.any(fixed < 0)
        or np.any(fixed >= len(p))
        or len(np.unique(fixed)) != len(fixed)
    ):
        raise ValueError("Controls and pins must be distinct in-range vertices")
    if (
        not np.isfinite(tension)
        or tension < 0
        or not 0 < min_edge_ratio <= 1 <= max_edge_ratio
        or not 0 < min_thickness_ratio <= 1
    ):
        raise ValueError("Invalid regularization or deformation bounds")
    pairs = np.asarray(thickness_pairs, dtype=int).reshape((-1, 2))
    if np.any(pairs < 0) or np.any(pairs >= len(p)):
        raise ValueError("Thickness pairs must be in range")
    e = np.unique(np.sort(e, axis=1), axis=0)
    i, j = e.T
    length = np.linalg.norm(p[i] - p[j], axis=1)
    if np.any(length < 1e-12):
        raise ValueError("Zero-length source edges are unsupported")
    weights = np.median(length) / length
    lap = coo_matrix(
        (
            np.r_[weights, weights, -weights, -weights],
            (np.r_[i, j, i, j], np.r_[i, j, j, i]),
        ),
        shape=(len(p), len(p)),
    ).tocsc()
    # A tiny rest prior also handles unused or disconnected source vertices.
    matrix = (lap.T @ lap + tension * lap + diags(np.full(len(p), 1e-8))).tocsc()
    free = np.setdiff1d(np.arange(len(p)), fixed)
    delta = np.zeros_like(p)
    delta[ids] = goals - p[ids]
    if len(free):
        solver = splu(matrix[free][:, free])
        delta[free] = solver.solve(-matrix[free][:, fixed] @ delta[fixed])
    original_pairs = p[pairs[:, 1]] - p[pairs[:, 0]] if len(pairs) else np.empty((0, 3))
    pair_length = np.linalg.norm(original_pairs, axis=1)
    if np.any(pair_length < 1e-12):
        raise ValueError("Thickness pairs must span a nonzero source thickness")
    direction = original_pairs / np.maximum(pair_length[:, None], 1e-12)
    strength = 1.0
    accepted = False
    for attempt in range(24):
        result = p + strength * delta
        ratio = np.linalg.norm(result[i] - result[j], axis=1) / length
        thickness = (
            np.sum((result[pairs[:, 1]] - result[pairs[:, 0]]) * direction, axis=1)
            / pair_length
            if len(pairs)
            else np.ones(1)
        )
        if (
            ratio.min() >= min_edge_ratio
            and ratio.max() <= max_edge_ratio
            and thickness.min() >= min_thickness_ratio
        ):
            accepted = True
            break
        strength *= 0.5
    if not accepted:
        raise ValueError("No displacement satisfied supplied deformation bounds")
    residual = np.linalg.norm(result[ids] - goals, axis=1)
    return result, {
        "method": "minimum-biharmonic surface displacement",
        "strength": strength,
        "edge_ratio_min": float(ratio.min()),
        "edge_ratio_max": float(ratio.max()),
        "thickness_ratio_min": float(thickness.min()),
        "control_error_max": float(residual.max()),
        "control_error_rms": float(np.sqrt(np.mean(residual**2))),
        "bounds_scope": "source edges and supplied signed thickness pairs; not an intersection or likeness proof",
    }
