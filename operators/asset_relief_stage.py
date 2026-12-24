"""Extract an axial prop and depth-separated plate from one calibrated RGB crop."""

import numpy as np
import cv2 as cv
from scipy.ndimage import gaussian_filter1d
from .asset_layout import sections
from .reference_volume import View


def profile(image, box, *, hue=(0, 40), saturation=75, brightness=45):
    x, y, r, b = box
    hsv = cv.cvtColor(image, cv.COLOR_RGB2HSV)
    h, s, v = cv.split(hsv[y:b, x:r])
    match = (h >= hue[0]) & (h <= hue[1]) & (s > saturation) & (v > brightness)
    match = cv.morphologyEx(
        match.astype("uint8"), cv.MORPH_CLOSE, np.ones((3, 5), "uint8")
    )
    n, idx, stats, _ = cv.connectedComponentsWithStats(match)
    if n < 2:
        raise ValueError("no contrasting body")
    fg = idx == (1 + stats[1:, 4].argmax())
    rows = np.flatnonzero(fg.any(1))
    if len(rows) < 6:
        raise ValueError("insufficient meridian")
    left = fg[rows].argmax(1)
    right = r - x - 1 - fg[rows, ::-1].argmax(1)
    center = np.median((left + right) * 0.5)
    rad = gaussian_filter1d(np.maximum(center - left, right - center), 1.05)
    t = np.arange(rows.min(), rows.max() + 1)
    radius = np.interp(t, rows, rad)
    mask = np.zeros(image.shape[:2], bool)
    mask[y + t, x:r] = abs(np.arange(r - x) - center) <= radius[:, None]
    view = View(mask, np.array([[1, 0, 0, 0], [0, 0, -1, 0]], float))
    w = sections(view, box, error=0.8)
    return dict(
        x=float(x + center),
        y=float(y + t.mean()),
        radius=float(radius.max()),
        height=int(len(t)),
        section=w.tolist(),
    ), mask


def parallax(image, box, opening, *, feather=3):
    """Estimate a foreground wall matte around a centered vertical object."""
    x, y, r, b = box
    a, c, d, e = opening
    gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    seed = np.zeros(gray.shape, "uint8")
    seed[y:b, x:r] = cv.GC_PR_FGD
    seed[c:e, a:d] = cv.GC_FGD
    cv.setRNGSeed(17)
    cv.grabCut(image, seed, None, None, None, 4, cv.GC_INIT_WITH_MASK)
    fg = (seed % 2).astype("uint8")
    contours = cv.findContours(fg, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    cv.drawContours(fg, [max(contours, key=cv.contourArea)], -1, 1, -1)
    return cv.GaussianBlur(fg.astype("f"), (0, 0), feather)
