"""Route registered image residuals to geometry only with multi-view support."""

import numpy as np
from .surface_frequency import split_residual


def image_bands(image, sigmas=(1.6, 5.0, 19.0)):
    """Telescoping log-intensity bands, fine to coarse, in pixels."""
    from scipy.ndimage import gaussian_filter

    x = np.asarray(image, dtype=float)
    s = np.asarray(sigmas, float)
    if x.ndim != 2 or not np.isfinite(x).all() or x.min() < 0 or x.max() > 255:
        raise ValueError("expected grayscale in [0,255]")
    if (
        s.shape != (3,)
        or not np.all(np.diff(s) > 0)
        or s[0] <= 0
        or not np.isfinite(s).all()
    ):
        raise ValueError("expected three increasing positive sigmas")
    x = np.log(x + 4.0)
    a, b, c = [gaussian_filter(x, r) for r in s]
    return dict(texture=x - a, detail=a - b, structure=b - c, base=c)


def project_evidence(
    count, triangles, bary, residual, derivative, normals, *, noise=0.08
):
    """Robust diagonal Gauss-Newton evidence per visible vertex along its normal."""
    if noise <= 0 or not np.isfinite(noise):
        raise ValueError("positive noise scale required")
    j = np.einsum("nki,nki->nk", derivative, normals[triangles])
    w = 1 / (1 + (residual[:, None] / noise) ** 2)
    # derivative already contains the perspective-correct vertex weights.
    if (
        not np.isfinite(j).all()
        or not np.isfinite(w).all()
        or np.any(triangles < 0)
        or np.any(triangles >= count)
    ):
        raise ValueError("invalid pixel observations")

    def scatter(values):
        return np.bincount(triangles.ravel(), weights=values.ravel(), minlength=count)

    return np.column_stack(
        [scatter(-w * j * residual[:, None]), scatter(w * j * j), scatter(bary)]
    )


def route_surface(
    points, faces, observations, *, scale, limit, threshold=0.65, rtol=1e-5
):
    """Diffuse each view independently, then veto conflicting normal corrections.

    Use distinct calibrated cameras. Unsupported and single-view regions abstain.
    """
    if len(observations) < 2 or not 0 < threshold <= 1 or not limit > 0:
        raise ValueError("need two or more views and positive thresholds")
    smoothed = []
    for obs in observations:
        if np.shape(obs) != points.shape or not np.isfinite(obs).all():
            raise ValueError("expected Nx3 evidence")
        field = split_residual(points, faces, obs, scale=scale, rtol=rtol)["coarse"]
        smoothed.append(field)
    g, h, m = np.moveaxis(np.asarray(smoothed), 2, 0)
    peak = np.max(h, axis=1, keepdims=True)
    valid = (
        (h > np.maximum(peak * 0.001, 1e-12))
        & (m > 0.02)
        & (np.array(observations)[:, :, 2] > 0)
    )
    step = np.clip(g / np.maximum(h, 1e-12), -limit, limit)
    weight = np.where(valid, np.sqrt(h.clip(0)), 0)
    sign = np.sign(step)
    consensus = abs((sign * valid).sum(0)) / np.maximum(valid.sum(0), 1)
    accepted = (valid.sum(0) >= 2) & (consensus >= threshold)
    estimate = (step * weight).sum(0) / np.maximum(weight.sum(0), 1e-12)
    delta = np.where(accepted, estimate, 0)
    return dict(
        delta=delta,
        refine=np.abs(delta) / limit,
        views=valid.sum(0),
        accepted=accepted,
        agreement=consensus,
    )
