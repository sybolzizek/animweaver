"""Transfer measured residual bands between corresponding smooth surfaces."""

import numpy as np
from .graph import _graph
from .surface_arap import local_rotations
from .surface_frequency import split_residual


def lift_cage(vertices, triangles, face_ids, barycentric):
    """Sample a coarse control mesh at explicit dense surface coordinates."""
    p, f, _, _ = _graph(vertices, triangles)
    ids = np.asarray(face_ids)
    b = np.asarray(barycentric, float)
    if (
        ids.ndim != 1
        or not len(ids)
        or not np.issubdtype(ids.dtype, np.integer)
        or ids.min() < 0
        or ids.max() >= len(f)
        or b.shape != (len(ids), 3)
        or not np.isfinite(b).all()
        or b.min() < -1e-7
        or not np.allclose(b.sum(1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("Expected valid triangle ids and barycentric rows")
    return np.einsum("ij,ijk->ik", b, p[f[ids]])


def transfer_detail(
    source,
    sculpt,
    target,
    triangles,
    *,
    scales=(),
    gains=None,
    mask=None,
    preserve=None,
):
    """Rotate residuals in local ARAP frames. Bands run finest to coarsest."""
    p, f, edges, _ = _graph(source, triangles)
    q = np.asarray(target, float)
    high = np.asarray(sculpt, float)
    if q.shape != p.shape or high.shape != p.shape or not np.isfinite(high).all():
        raise ValueError("Need matching dense Nx3 arrays")
    _graph(q, f)
    if len(np.unique(edges)) != len(p):
        raise ValueError("Cannot orient isolated samples")
    levels = np.asarray(scales, float)
    if (
        levels.ndim != 1
        or not np.isfinite(levels).all()
        or np.any(levels <= 0)
        or np.any(np.diff(levels) <= 0)
    ):
        raise ValueError("Scales must be positive and increasing")
    weights = np.ones(len(levels) + 1) if gains is None else np.asarray(gains, float)
    if weights.shape != (len(levels) + 1,) or not np.isfinite(weights).all():
        raise ValueError("Expected a gain per band including the final coarse residual")
    mix = np.ones(len(p)) if mask is None else np.asarray(mask, float)
    if (
        mix.shape != (len(p),)
        or not np.isfinite(mix).all()
        or np.any((mix < 0) | (mix > 1))
    ):
        raise ValueError("Mask requires one value in [0,1] per sample")
    if preserve is not None and not len(levels):
        raise ValueError("Preservation requires a split")
    i, j = edges.T
    d = p[i] - p[j]
    rot = local_rotations(q, i, j, 1 / np.linalg.norm(d, axis=1), d)
    remainder = high - p
    reconstructed = np.zeros_like(p)
    detail = np.zeros_like(p)
    reports = []
    for strength, scale in zip(weights[:-1], levels):
        split = split_residual(p, f, remainder, scale=scale, preserve=preserve)
        remainder = split["coarse"]
        detail += strength * split["fine"]
        reconstructed += split["fine"]
        reports.append(split["report"])
    detail += weights[-1] * remainder
    moved = np.einsum("ijk,ik->ij", rot, detail) * mix[:, None]
    if not np.isfinite(moved).all():
        raise ArithmeticError("Nonfinite transferred detail")
    return dict(
        positions=q + moved,
        offset=moved,
        report=dict(
            splits=reports,
            reconstruction_error_max=float(
                np.linalg.norm(reconstructed + remainder - (high - p), axis=1).max()
            ),
            rotation_length_error_max=float(
                abs(
                    np.linalg.norm(moved, axis=1) - mix * np.linalg.norm(detail, axis=1)
                ).max()
            ),
        ),
    )
