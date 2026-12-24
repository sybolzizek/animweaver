"""Robust diffuse-light normalization using measured surface normals."""

import numpy as np
from scipy.ndimage import gaussian_filter
from operators.reference_fields import bands


def normalize(rgb, normals, confidence, *, radius=11):
    """Estimate differential log albedo, fine contrast and support; no absolute BRDF."""
    rgb = np.asarray(rgb, float) / 255
    n = np.asarray(normals, float)
    if (
        n.shape != rgb.shape
        or rgb.shape[:2] != confidence.shape
        or not np.isfinite(n).all()
    ):
        raise ValueError("expected dense registered RGB, normals and confidence")
    valid = (confidence > 0.55) & (np.linalg.norm(n, axis=2) > 0.8)
    if valid.sum() < 100:
        raise ValueError("insufficient visible surface")
    x, y, z = n.transpose(2, 0, 1)
    A = np.stack(
        [np.ones_like(x), x, y, z, x * y, y * z, x * z, x * x - y * y, 3 * z * z - 1], 2
    )
    log = np.log(0.04 + rgb)
    lum = log.mean(2)
    X = A[valid]
    Y = lum[valid]
    weight = confidence[valid]
    for _ in range(6):
        B = X.T * weight
        beta = np.linalg.solve(B @ X + np.eye(9) * 1.5, B @ Y)
        error = X @ beta - Y
        weight = confidence[valid] / (1 + (error / 0.145) ** 2)
    residual = lum - A @ beta

    def blur(a):
        return gaussian_filter(a, radius)

    mask = confidence * valid
    mid = residual - blur(residual * mask) / np.maximum(0.0001, blur(mask))
    chroma = log - lum[..., None]
    chroma -= np.median(chroma[valid], axis=0)
    _, _, fine, rms, w = bands(rgb * 255, mask, 2)
    gain = np.clip(0.55 * residual + 0.45 * mid, -0.28, 0.21)
    return np.dstack(
        [gain[..., None] + np.clip(chroma, -0.095, 0.095), fine, rms, w]
    ).astype("f")
