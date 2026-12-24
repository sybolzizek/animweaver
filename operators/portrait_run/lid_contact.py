"""Rig-space lid correctives in millimetres, forward +Z."""

import numpy as np
from scipy.spatial import cKDTree
from scipy import sparse
from .articulation import blink


def envelope(rest, posed, faces, center, radius, ring, *, padding=0.48):
    """Separate outer tissue from a rotating globe. Exclude internal socket folds.
    Conservative swept sphere around the bone pivot, independent of gaze.
    """
    if radius <= 0 or padding < 0 or rest.shape != posed.shape:
        raise ValueError("invalid contact envelope")
    a = rest - center
    p = posed - center
    dist = np.linalg.norm(a, axis=1)
    visible = (
        (a[:, 2] > 0.35 * radius) & (dist > 0.892 * radius) & (dist < 1.57 * radius)
    )
    visible[ring] = True
    near = np.linalg.norm(p[:, :2], axis=1)
    support = visible & (near < radius + padding)
    # The subdivided cage cuts chords across the sphere. Add a small sag allowance.
    target = np.sqrt(np.maximum(0, (radius + padding) ** 2 - near**2))
    gap = np.where(support, np.maximum(0, target - p[:, 2]), 0)
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    G = sparse.csr_matrix((np.ones(len(e)), e.T), shape=(len(rest),) * 2)
    G = G + G.T
    G = sparse.diags(1 / np.maximum(1, G.sum(1).A1)) @ G
    correction = gap.copy()
    for _ in range(4):
        correction = np.maximum(gap, 0.74 * (G @ correction) * visible)
    out = posed.copy()
    out[:, 2] += correction
    return out


def blink_samples(
    vertices,
    faces,
    center,
    globe,
    top,
    bottom,
    side,
    *,
    skin_count=3931,
    baseline=0.0,
    steps=5,
):
    """Sample absolute FLAME skin positions from baseline closure through full blink."""
    if steps < 2 or not 0 <= baseline < 1 or skin_count != 3931:
        raise ValueError("expected FLAME skin and increasing closure range")
    ring = np.r_[top, bottom]
    radius = np.linalg.norm(globe - center, axis=1).max()
    field = blink(vertices, faces, side, center, ring, radius + 0.24)
    fs = faces[faces.max(1) < skin_count]
    p = vertices[:skin_count]
    return np.stack(
        [
            envelope(p, p + t * field[:skin_count], fs, center, radius, ring)
            for t in np.linspace(baseline, 1, steps)
        ]
    )


def follow(points, rest, displacement, *, anchors=None):
    """Transfer a cage field to separate lash, waterline or trim geometry."""
    d, i = cKDTree(rest).query(points if anchors is None else anchors, k=4)
    w = 1 / (0.01 + d * d)
    return points + (displacement[i] * (w / w.sum(1, keepdims=True))[..., None]).sum(1)
