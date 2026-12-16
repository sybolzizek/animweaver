import numpy as np


def aligned_displacements(fields, axis):
    """Report same-direction stacking per vertex in the input displacement units."""
    a = np.asarray(axis, float)
    if a.shape != (3,) or not np.isfinite(a).all() or not np.linalg.norm(a):
        raise ValueError("expected a nonzero direction")
    d = np.asarray(fields, float)
    if d.ndim != 3 or d.shape[-1] != 3 or not len(d) or not np.isfinite(d).all():
        raise ValueError("expected K x N x 3 fields")
    projected = d @ (a / np.linalg.norm(a))
    total = projected.sum(0)
    excess = np.maximum(0, np.abs(total) - np.abs(projected).max(0))
    return total, excess
