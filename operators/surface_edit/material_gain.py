"""Bounded material gain estimation from registered colour observations."""
import numpy as np
from scipy.ndimage import gaussian_filter


def surface_gain(target, probe, confidence, *, radius=3., response=2.1,
                 limit=1.2, grain=1., floor=.05):
    """Return multiplicative RGB gain and signed luminance detail.

    Inputs are registered display RGB in [0,1], with one support weight per pixel.
    The output estimates a material correction under the probe lights. It cannot
    disambiguate cast shadows from pigment without other observations. Mask
    occluders and highlights before use. Outside support the multiplier is one.
    """
    a, b, w = [np.asarray(x, float) for x in (target, probe, confidence)]
    if (a.shape != b.shape or a.ndim != 3 or a.shape[-1] != 3
            or a.shape[:2] != w.shape or not w.size
            or any(not np.isfinite(x).all() or x.min() < 0 or x.max() > 1
                   for x in (a, b, w))):
        raise ValueError("Expected registered RGB and confidence in [0,1]")
    if (not np.isfinite([radius, response, limit, grain, floor]).all()
            or min(radius, response, limit, floor) <= 0 or grain < 0 or limit > 20):
        raise ValueError("Invalid gain parameters")

    def blurred(x):
        return gaussian_filter(x, (radius, radius, 0), mode="reflect")

    support = w[..., None]
    residual = np.log(a + floor) - np.log(b + floor)
    low = blurred(residual * support) / np.maximum(blurred(support), 1e-8)
    fine = residual - low
    gain = response * (low + grain * fine)
    detail = fine @ np.array([.2126, .7152, .0722])
    return np.exp(np.clip(gain, -limit, limit)*support), detail*w

