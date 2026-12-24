"""Blend registered image fields on rectangular surface charts without a camera rig."""

import numpy as np


def chart_field(image, observations, size):
    """Each row,column,3 chart supplies pixel x,y and non-negative confidence.
    Return a dense chart and its confidence sum. Out-of-image samples get no vote.
    """
    import cv2

    h, w = size
    src = np.asarray(image, np.float32)
    if src.ndim != 3 or min(size) < 2 or src.shape[2] < 2:
        raise ValueError("Expected a multichannel field and positive chart dimensions")
    total = np.zeros((h, w), np.float32)
    out = np.zeros((h, w, src.shape[2]), np.float32)
    for item in observations:
        pts = np.asarray(item, np.float32)
        if (
            pts.ndim != 3
            or pts.shape[-1] != 3
            or not np.isfinite(pts).all()
            or (pts[:, :, 2] < 0).any()
        ):
            raise ValueError("Invalid observation")
        grid = np.meshgrid(
            np.linspace(0, pts.shape[1] - 1, w, dtype="f"),
            np.linspace(0, pts.shape[0] - 1, h, dtype="f"),
        )
        x, y, weight = cv2.remap(pts, *grid, cv2.INTER_LINEAR).transpose(2, 0, 1)
        weight = weight * (
            (x >= 0) & (x <= src.shape[1] - 1) & (y >= 0) & (y <= src.shape[0] - 1)
        )
        out += cv2.remap(src, x, y, cv2.INTER_LINEAR) * weight[..., None]
        total += weight
    return out / np.maximum(total[..., None], 1e-8), total


def normals(points, faces):
    points = np.asarray(points, float)
    faces = np.asarray(faces, int)
    a, b, c = points[faces].transpose(1, 0, 2)
    n = np.zeros_like(points)
    cross = np.cross(b - a, c - a)
    for ix in faces.T:
        np.add.at(n, ix, cross)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def panel_strain(rest, posed, axis=0, radius=2):
    """Signed fractional length change on a chart, averaged over a local span."""
    r, p = (np.asarray(v, float) for v in (rest, posed))
    if (
        r.shape != p.shape
        or r.ndim != 3
        or r.shape[-1] != 3
        or axis not in (0, 1)
        or not isinstance(radius, int)
        or radius < 1
        or min(r.shape[:2]) < 2
        or not (np.isfinite(r).all() and np.isfinite(p).all())
    ):
        raise ValueError("Expected matching finite surface charts and a positive span")

    def span(v):
        v = np.swapaxes(v, 0, axis)
        d = np.linalg.norm(np.diff(v, axis=0), axis=-1)
        path = np.vstack((np.zeros_like(d[:1]), d.cumsum(axis=0)))
        i = np.arange(len(v))
        return (
            path[np.minimum(i + radius, len(v) - 1)] - path[np.maximum(i - radius, 0)]
        )

    base = span(r)
    if (base < 1e-9).any():
        raise ValueError("Collapsed rest span")
    return np.swapaxes(span(p) / base - 1, 0, axis)


def relief_hint(luma, trust, *, radius=10):
    """Band-limited height prior from vertical light gradients, not metric depth.
    Positive values represent a light-to-dark transition in top-lit views.
    """
    import cv2

    a, w = (np.asarray(v, "f") for v in (luma, trust))
    if (
        a.ndim != 2
        or w.shape != a.shape
        or not np.isfinite(radius)
        or radius <= 0
        or not np.isfinite(a).all()
        or not np.isfinite(w).all()
        or (w < 0).any()
        or (w > 1).any()
    ):
        raise ValueError("Invalid luma, confidence or spatial scale")

    def band(s):
        den = cv2.GaussianBlur(w, (0, 0), s)
        m = cv2.GaussianBlur(w * a, (0, 0), s) / np.maximum(den, 1e-6)
        return -cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3) * s * 0.125 * den

    return np.tanh(3 * (band(0.55 * radius) - 0.65 * band(2 * radius))) * w
