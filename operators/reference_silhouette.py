"""Extract editable objects from isolated RGB component observations."""

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .asset_parts import domain
from .asset_layout import sections, construct
from .reference_volume import View


def component(rgb, box):
    """Connected subject on a plain background. The returned mask keeps full image coordinates."""
    x, y, r, b = box
    if (
        rgb.ndim != 3
        or rgb.shape[-1] != 3
        or rgb.dtype != np.uint8
        or not (0 <= x < r <= rgb.shape[1] and 0 <= y < b <= rgb.shape[0])
    ):
        raise ValueError("invalid box")
    crop = rgb[y:b, x:r].astype("f")
    background = np.median(np.concatenate([crop[0], crop[-1]]), axis=0)
    gap = np.linalg.norm(crop - background, axis=2)
    _, label = cv.threshold(np.clip(gap, 0, 255).astype("uint8"), 0, 1, cv.THRESH_OTSU)
    count, idx, stats, _ = cv.connectedComponentsWithStats(label)
    if count < 2:
        raise ValueError("empty component")
    mask = np.zeros(rgb.shape[:2], bool)
    mask[y:b, x:r] = idx == 1 + stats[1:, 4].argmax()
    return mask


def sheet(rgb, box, step=11):
    """Produce UV registered surface rooted at the bottom of the observed stem."""
    mask = component(rgb, box)
    xy, f = domain(cv.erode(mask.astype("uint8"), np.ones((3, 3), "uint8")), step)
    span = np.ptp(xy[:, 1])
    root = xy[xy[:, 1] > xy[:, 1].max() - 0.02 * span].mean(0)
    p = (xy - root) * [1, -1] / span
    uv = (xy + 0.5) / rgb.shape[1::-1] * [1, -1] + [0, 1]
    return dict(p=p, f=f, uv=uv)


def axial(rgb, box, *, height, sides=12, repeat=3):
    """Fit the main envelope. Repeat the central unobscured strip around the axis."""
    if (
        height <= 0
        or not np.isfinite(height)
        or not isinstance(repeat, (int, np.integer))
        or not isinstance(sides, (int, np.integer))
        or repeat < 1
        or sides < 3
        or sides % repeat
    ):
        raise ValueError("invalid dimensions or repeat")
    mask = component(rgb, box).astype("uint8")
    # Specular glints and translucent panels are inside the contour.
    contours = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    cv.drawContours(mask, contours, -1, 1, -1)
    diam = int(np.ptp(np.where(mask)[1]) * 0.064) | 1
    mask = cv.morphologyEx(
        mask.astype("uint8"),
        cv.MORPH_OPEN,
        cv.getStructuringElement(cv.MORPH_ELLIPSE, (diam, diam)),
    )
    y, x = np.nonzero(mask)
    if len(x) < 24 or np.ptp(y) < 2 or np.ptp(x) < 2:
        raise ValueError("insufficient axial support")
    xc = 0.5 * (x.max() + x.min())
    yy = np.arange(y.min(), y.max() + 1)
    width = np.asarray(
        [
            min(xc - xs[0], xs[-1] - xc) * 2 if len(xs) else 0
            for xs in (np.flatnonzero(mask[j]) for j in yy)
        ]
    )
    width = gaussian_filter1d(width, 1.15)
    silhouette = np.zeros_like(mask)
    silhouette[yy] = abs(np.arange(mask.shape[1]) - xc) <= width[:, None] * 0.5
    cam = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0]])
    profile = sections(
        View(silhouette, cam), (box[0], yy[0], box[2], yy[-1] + 1), error=1.7
    )
    diameter = height * width.max() / np.ptp(yy)
    p, polys = construct(
        dict(sides=sides), np.zeros(3), [diameter, diameter, height], np.eye(3), profile
    )
    f = []
    uv = []
    for fi, face in enumerate(polys):
        for i in range(1, len(face) - 1):
            ids = np.array([face[0], face[i], face[i + 1]])
            t = (ids - face[0] + face[0] % (sides // repeat)) % sides
            # Adjacent ring endpoints across the seam must sample opposite ends of the strip.
            if fi >= len(polys) - 2:
                t = np.zeros(3)
            t = np.clip(t * repeat / sides, 0, 1) - 0.5
            z = p[ids, 2] / height + 0.5
            x = xc + t * profile[ids // sides, 1] * width.max() * 0.5
            f.append(ids)
            uv.append(
                np.c_[
                    (x + 0.5) / mask.shape[1],
                    1 - (yy[-1] + 0.5 - z * np.ptp(yy)) / mask.shape[0],
                ]
            )
    return dict(p=p, f=np.array(f), uv=np.array(uv))


def pierced(gray, box, *, black_level=None):
    """Extract the connected dark lattice including internal negative space."""
    from skimage.measure import find_contours, approximate_polygon

    x, y, r, b = box
    if not 0 <= x < r <= gray.shape[1] or not 0 <= y < b <= gray.shape[0]:
        raise ValueError("invalid lattice region")
    sample = gray[y:b, x:r]
    if sample.ndim != 2 or sample.dtype != np.uint8 or min(sample.shape) < 8:
        raise ValueError("need a greyscale crop")
    if black_level is None:
        _, raw = cv.threshold(sample, 0, 1, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
    elif 0 <= black_level < 255:
        raw = (sample <= black_level).astype("uint8")
    else:
        raise ValueError("invalid black level")
    if raw.all() or not raw.any():
        raise ValueError("empty lattice")
    # Only the connected frame is load bearing.
    # Retain crossings but thin out poorly separated background patches.
    raw = cv.morphologyEx(
        raw, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))
    )
    count, idx, stats, _ = cv.connectedComponentsWithStats(raw)
    if count < 2:
        raise ValueError("empty lattice")
    fg = (idx == 1 + stats[1:, 4].argmax()).astype("uint8")
    # Pixel-center chain codes backtrack at single pixel spurs. Contour a
    # continuous signed boundary instead so extrusion never sees a 180° cusp.
    field = cv.GaussianBlur(np.pad(fg.astype("f"), 3), (5, 5), 0.66)
    paths = []
    for path in find_contours(field, 0.5):
        c = path[:, ::-1] - 3
        if cv.contourArea(c.astype("f")) < 3:
            continue
        q = approximate_polygon(c, 0.27)[:-1]
        if len(q) >= 3:
            paths.append(((q + 0.5) / np.array(fg.shape[::-1]) - 0.5) * [1, -1])
    if not paths:
        raise ValueError("no usable contour")
    return {f"path{i}": v for i, v in enumerate(paths)}
