"""Ease a simulated tube into a measured shoulder at the proximal seam."""

import numpy as np


def dome(cache, center, radii, *, rows=5, ease=0.7):
    a = np.array(cache, float, copy=True)
    if (
        a.ndim != 4
        or a.shape[-1] != 3
        or rows >= a.shape[2]
        or rows < 2
        or min(radii) <= 0
    ):
        raise ValueError("Invalid tube or shoulder dimensions")
    center = np.asarray(center)
    radii = np.asarray(radii)
    part = a[:, :, :rows]
    norm = (part - center) / radii
    r = np.linalg.norm(norm, axis=-1, keepdims=True)
    blended = np.maximum(0.0, 1.0 - r) + np.minimum(0.0, 1.0 - r) * ease
    t = np.linspace(1, 0, rows)[None, None, :, None]
    part += t * t * (3 - 2 * t) * blended * norm / np.maximum(1e-9, r) * radii
    # Cap with rings ordered by the simulated circumferential coordinate.
    v = part[:, :, 0]
    pole = (v.mean(axis=1) - center) / radii
    pole = pole / np.maximum(1e-9, np.linalg.norm(pole, axis=-1, keepdims=True))
    rings = []
    for alpha in [0.001, 0.25, 0.5, 0.75]:
        direction = (1 - alpha) * pole[:, None] + alpha * (v - center) / radii
        rings.append(
            center
            + radii
            * direction
            / np.maximum(1e-9, np.linalg.norm(direction, axis=-1, keepdims=True))
        )
    return np.concatenate([np.stack(rings, axis=2), a], axis=2).astype("f")
