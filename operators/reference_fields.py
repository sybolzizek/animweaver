"""Bounded measurements from calibrated images. These are priors, not measured BRDFs."""

import numpy as np


def bands(rgb, mask, radius):
    """Masked log luminance and chromaticity residuals. Exclude boundary leakage."""
    import cv2

    x = np.asarray(rgb, "f") / 255
    w = np.asarray(mask, "f")
    if x.shape != w.shape + (3,) or radius <= 0 or not np.isfinite(x).all():
        raise ValueError("expected an RGB image and matching support")

    def blur(a, s):
        return cv2.GaussianBlur(a, (0, 0), s)

    def mean(a, s):
        return blur(a * w, s) / np.maximum(blur(w, s), 1e-5)

    log = np.log(0.045 + x)
    l = log.mean(2)
    chroma = log - l[..., None]
    local = l - mean(l, radius)
    fine = l - mean(l, 1.35)
    trust = w * np.clip((blur(w, 2) - 0.48) * 2.2, 0, 1)
    return chroma, local, fine, np.sqrt(blur(fine**2 * w, 3)), trust


def atlas_pull(p, faces, uv, M, fields, size, raster):
    """Orthographic z-tested pullback; final channel is support, padded across UV gaps."""
    from scipy.ndimage import distance_transform_edt

    h, w = fields.shape[:2]
    screen = p @ M[:, :3].T + M[:, 3]
    axis = np.cross(M[1, :3], M[0, :3])
    z = p @ (axis / np.linalg.norm(axis))
    depth = raster(screen[faces], w, h, z[faces])
    owner, bc = raster(uv * [size, -size] + [-0.5, size - 0.5], size, size)
    valid = owner >= 0
    result = np.zeros((size, size, fields.shape[2]), "f")
    for rows in np.array_split(np.arange(size), 32):
        y, x = np.where(valid[rows])
        if not len(x):
            continue
        y = rows[y]
        tri = faces[owner[y, x]]
        xy = (screen[tri] * bc[y, x, :, None]).sum(1)
        delta = np.abs(
            (z[tri] * bc[y, x]).sum(1)
            - depth[
                np.clip(np.rint(xy[:, 1]).astype(int), 0, h - 1),
                np.clip(np.rint(xy[:, 0]).astype(int), 0, w - 1),
            ]
        )
        from scipy.ndimage import map_coordinates

        samples = np.stack(
            [
                map_coordinates(f, xy[:, ::-1].T, order=1)
                for f in fields.transpose(2, 0, 1)
            ],
            1,
        )
        samples[:, -1] *= np.clip(2 - delta, 0, 1)
        result[y, x] = samples
    nearest = distance_transform_edt(
        ~valid, return_distances=False, return_indices=True
    )
    return result[tuple(nearest)]


def flow(rgb, mask, sigma=3.0):
    """Undirected structure tensor tangent encoded as double-angle vector."""
    from scipy.ndimage import gaussian_filter

    l = np.log(0.045 + np.mean(rgb, axis=2) / 255)
    dy, dx = np.gradient(gaussian_filter(l, 0.9))
    a, b, c = [gaussian_filter(v * mask, sigma) for v in (dx**2, dy**2, dx * dy)]
    return np.stack([b - a, -2 * c], 2) / (a + b + 1e-5)[..., None]


def guide_field(paths, camera, field, strength=0.55):
    """Bend projected guide tangents without moving roots or changing segment lengths."""
    from numpy.linalg import norm

    g = np.asarray(paths, float)
    m = np.asarray(camera, float)
    xy = g @ m[:, :3].T + m[:, 3]
    h, w = field.shape[:2]
    x, y = np.rint(xy[:, :-1]).astype(int).transpose(2, 0, 1)
    f = field[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]
    angle = 0.5 * np.arctan2(f[..., 1], f[..., 0])
    axis = np.stack([np.cos(angle), np.sin(angle)], 2)
    step = np.diff(xy, axis=1)
    change = axis * (step * axis).sum(2, keepdims=True) - step
    weight = norm(f, axis=2) * ((x >= 0) & (x < w) & (y >= 0) & (y < h))
    weight *= np.linspace(0, 1, len(g[0]) - 1) * strength
    v = np.diff(g, axis=1)
    t = v + (change * weight[..., None]) @ np.linalg.pinv(m[:, :3]).T
    t *= norm(v, axis=2, keepdims=True) / np.maximum(
        1e-12, norm(t, axis=2, keepdims=True)
    )
    return np.concatenate([g[:, :1], g[:, :1] + t.cumsum(1)], 1)
