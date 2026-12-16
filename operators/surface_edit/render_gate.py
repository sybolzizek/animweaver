"""Native-image acceptance for surface proposals, using pre-registered masks."""

import numpy as np
from .fusion import _contrast


def rendered_errors(reference, candidate, masks):
    """Fixed multiscale contrasts and gradients, with a weak luminance term.
    Returns a diagnostic, not an identity probability. Inputs grayscale uint8.
    """
    import cv2 as cv

    if candidate.shape != reference.shape:
        raise ValueError("render size changed")
    a, b = map(_contrast, (reference, candidate))
    delta = []
    for sigma in (1.0, 3.0, 6.0):
        u, v = (cv.GaussianBlur(im, (0, 0), sigma) for im in (a, b))
        delta.append(np.abs(u - v))
        dy, dx = np.gradient(u - v)
        delta.append(np.hypot(dx, dy) * sigma)
    error = (
        np.mean(delta, axis=0)
        + 0.18 * np.abs(reference.astype(float) - candidate) / 255
    )
    result = {}
    for name, mask in masks.items():
        w = np.asarray(mask, float)
        if (
            w.shape != error.shape
            or not np.isfinite(w).all()
            or w.min() < 0
            or not w.any()
        ):
            raise ValueError("invalid image support")
        result[name] = float(np.average(error, weights=w))
    if not result:
        raise ValueError("empty image support")
    return result


def choose_render(scores, *, max_increase=0.03, min_gain=0.001):
    """First candidate is the baseline. All views and regions must be present.
    Average within view first. Per-region regressions above tolerance veto a proposal.
    """
    if (
        not scores
        or min(max_increase, min_gain) < 0
        or not np.isfinite([max_increase, min_gain]).all()
    ):
        raise ValueError("invalid selection thresholds")
    base = next(iter(scores))
    control = scores[base]
    if not control or not all(control.values()):
        raise ValueError("no observations")
    winner = base
    best = 0.0
    report = {}
    for name, views in scores.items():
        if views.keys() != control.keys():
            raise ValueError("missing camera")
        reasons = []
        gains = []
        for k, values in views.items():
            if values.keys() != control[k].keys():
                raise ValueError("missing region")
            relative = []
            for region, x in values.items():
                if not np.isfinite(x) or x < 0:
                    raise ValueError("invalid image error")
                change = (x - control[k][region]) / max(1e-8, control[k][region])
                if change > max_increase:
                    reasons.append([k, region])
                relative.append(-change)
            gains.append(np.mean(relative))
        gain = float(np.mean(gains))
        report[name] = dict(gain=gain, regressions=reasons)
        if not reasons and gain >= min_gain and gain > best:
            winner = name
            best = gain
    return winner, report
