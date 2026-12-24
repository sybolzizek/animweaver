"""UV-space intrinsic estimate for an existing textured mesh."""

import numpy as np


def atlas_split(rgb, uv, tri, normals, strength=0.65, radius=36):
    import cv2 as cv
    from .asset_adaptive import lighting

    h, w = rgb.shape[:2]
    xy = np.rint((uv * [1, -1] + [0, 1]) * [w - 1, h - 1]).astype("int32")
    field = np.zeros((h, w, 3), "f")
    for face, n in zip(xy[tri], normals[tri].mean(1)):
        cv.fillConvexPoly(field, face, tuple(n))
    valid = np.linalg.norm(field, axis=-1) > 0.5
    x = rgb.astype("f") / 255
    sampled = valid.copy()
    sampled[1::2] = False
    sampled[:, 1::2] = False
    _, light = lighting(x, field, sampled.astype("f"))

    def blur(a, s):
        return cv.GaussianBlur(a.astype("f"), (0, 0), s)

    def average(a, m, s):
        return blur(a * m, s) / np.maximum(blur(m.astype("f"), s), 1e-5)

    low = average(np.log(light), sampled, 4)
    y = np.log(0.012 + x @ np.array([0.213, 0.715, 0.072], dtype="f")) - low / 2.2
    base = average(y, valid, radius)
    center = np.median(y[valid])
    gain = np.clip(center - base - low / 2.2, -0.22, 0.37)
    gain *= np.clip((x.mean(2) - 0.08) / 0.22, 0, 1)
    albedo = np.clip(x * np.exp(strength * gain[..., None]), 0, 1)
    mid = blur(y, 1.4) - blur(y, 8)
    return albedo, np.clip(0.5 + mid, 0, 1), gain
