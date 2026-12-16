"""Differentials of visible profiles sampled on ordered parallel image lines."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp
from scipy.ndimage import minimum_filter1d
from scipy.signal import find_peaks
from scipy.special import logsumexp, softmax

from .differential import differential


@dataclass(frozen=True)
class ProfileFeatures:
    """Quadratic weights relative to Outline, with measurement scales in pixels."""

    span_px: float = 6.0
    prominence_px: float = 1.0
    extrema: float = 1.0
    curvature: float = 0.35

    def __post_init__(self):
        if (
            not np.isfinite(
                [self.span_px, self.prominence_px, self.extrema, self.curvature]
            ).all()
            or min(self.span_px, self.prominence_px) <= 0
            or min(self.extrema, self.curvature) < 0
        ):
            raise ValueError("invalid profile settings")


def _peaks(x, y, sign, temp):
    """Soft peak value and position, differentiated w.r.t. profile height."""
    v = sign * x / temp
    w = softmax(v)
    location = w @ y
    return np.array([sign * temp * logsumexp(v), location]), np.stack(
        (w, sign * w * (y - location) / temp)
    )


def _run(x, target, t, weight, settings):
    """Linearize a connected run. X is outward height and t is the scan coordinate."""
    step = abs(t[1] - t[0])
    k = max(1, round(settings.span_px / step))
    r = max(1, round(k * 0.5))
    n = len(t)
    if n < 2 * (k + r) + 1:
        return
    # Apply identical small filters to both profiles before differentiating.
    kernel = np.exp(-0.5 * (np.arange(-r, r + 1) / max(0.5, k * 0.25)) ** 2)
    kernel /= kernel.sum()
    G = sp.diags(kernel, np.arange(2 * r + 1), shape=(n - 2 * r, n), format="csr")
    h = G @ x
    goal = G @ target
    y = t[r:-r]
    trust = minimum_filter1d(weight, 2 * (k + r) + 1)[k + r : n - k - r]
    span = k * step
    if settings.curvature:
        centers = np.arange(k, len(y) - k)
        indices = centers[:, None] + np.array([-k, 0, k])

        def triples(z):
            return np.column_stack((z, y, np.zeros_like(y)))[indices]

        cur, blocks = differential(triples(h), "curvatures")
        desired, _ = differential(triples(goal), "curvatures")
        # Vector curvature of a planar profile, varied in the outward direction only.
        scale = span**2
        jac = [
            sum(
                sp.diags(block[:, axis, 0]) @ G[indices[:, j]]
                for j, block in enumerate(blocks)
            )
            for axis in range(2)
        ]
        yield (
            sp.vstack(jac) * scale,
            ((cur - desired)[:, :2].T.ravel() * scale),
            np.tile(trust * settings.curvature, 2),
            "curvature",
        )
    if settings.extrema:
        for sign in [1.0, -1.0]:
            peaks, _ = find_peaks(
                sign * goal, prominence=settings.prominence_px, distance=k
            )
            for center in peaks:
                if center < k or center + k >= len(y):
                    continue
                win = slice(center - k, center + k + 1)
                temp = max(0.5, span * 0.12)
                val, J = _peaks(h[win], y[win], sign, temp)
                desired, _ = _peaks(goal[win], y[win], sign, temp)
                w = settings.extrema * trust[center - k] * k
                yield sp.csr_matrix(J) @ G[win], val - desired, np.full(2, w), "extrema"


def profile_rows(xy, directions, selected, residual, weights, settings):
    """Map profile height increments to feature increments. Never span a missing row."""
    if not isinstance(settings, ProfileFeatures):
        raise ValueError("expected ProfileFeatures")
    n = np.asarray(directions, float)[selected]
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    if not np.allclose(n, n[0], atol=1e-7):
        raise ValueError("profile features need parallel outward directions")
    goal = xy[selected] @ n[0]
    t = xy[selected] @ np.array([-n[0, 1], n[0, 0]])
    dt = np.diff(t)
    if not (np.all(dt > 0) or np.all(dt < 0)):
        raise ValueError("profile scanlines must be strictly ordered")
    if len(t) < 5:
        return
    pitch = np.median(abs(dt))
    gap = (np.diff(selected) != 1) | ~np.isclose(abs(dt), pitch, rtol=1e-4, atol=1e-7)
    for ix in np.split(np.arange(len(t)), np.flatnonzero(gap) + 1):
        if len(ix) < 5:
            continue
        for J, err, w, kind in _run(
            goal[ix] + residual[ix], goal[ix], t[ix], weights[selected[ix]], settings
        ):
            M = J.tocoo()
            yield (
                sp.csr_matrix((M.data, (M.row, ix[M.col])), shape=(len(err), len(t))),
                err,
                w,
                kind,
            )
