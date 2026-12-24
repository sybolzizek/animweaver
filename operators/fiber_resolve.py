"""Reconstruct subpixel filament contrast on a Cycles plate of the same groom.

The plate carries the illumination. Sampled evaluated 3D guides carry the
tangent, variable widths, fine colour and shadows. Occluders use the calibrated
triangle rasterizer. Only camera-space paths at the current exposure are used.
"""

import math
import numpy as np
from .surface_edit.triangle_feedback import raster


def _walk(paths, radius, camera, depth, signal, seeds):
    # Repeated bilinear splats at subpixel intervals with a short optical
    # attenuation length. Camera looks down the local negative Z axis.
    h, w = depth.shape
    fx, fy, cx, cy = camera
    for k in range(len(paths)):
        p = paths[k]
        strength = seeds[k]
        px = p[0, 0]
        py = p[0, 1]
        d = -p[0, 2]
        u = cx + fx * px / d
        v = cy + fy * py / d
        for j in range(1, len(p)):
            qx = p[j, 0]
            qy = p[j, 1]
            end = -p[j, 2]
            x = cx + fx * qx / end
            y = cy + fy * qy / end
            if max(u, x) > 0 and max(v, y) > 0 and min(u, x) < w and min(v, y) < h:
                dx = x - u
                dy = y - v
                n = math.sqrt(dx * dx + dy * dy)
                count = int(1 + n * 1.32)
                power = radius[k, j] * fx / d * min(1.0, n / count)
                # Longitudinal anisotropy on curved fibers. Vary the cuticle
                # tilt by guide ID, stable when the actor moves.
                tx = qx - px
                ty = qy - py
                tz = d - end
                length = math.sqrt(tx * tx + ty * ty + tz * tz) + 1.0e-10
                alignment = (
                    0.6 * tx + 0.39 * ty + 0.69 * tz
                ) / length - 0.083 * strength
                lobe = math.exp(-10.5 * alignment * alignment)
                for step in range(count):
                    s = (step + 0.5) / count
                    xs = u + s * dx
                    ys = v + s * dy
                    if xs < 0 or ys < 0 or xs >= w - 1 or ys >= h - 1:
                        continue
                    a = int(xs)
                    b = int(ys)
                    dt = d + s * (end - d)
                    for ii in range(4):
                        i = a + ii % 2
                        m = b + ii // 2
                        dz = dt - depth[m, i]
                        if dz >= 0:
                            continue
                        weight = (1.0 - abs(i - xs)) * (1.0 - abs(m - ys)) * power
                        sheet = signal[m, i, 3]
                        if dt < sheet:
                            fade = math.exp((dt - sheet) / 0.006)
                            signal[m, i, 0] *= fade
                            signal[m, i, 1] *= fade
                            signal[m, i, 2] *= fade
                            signal[m, i, 3] = dt
                        elif dt > sheet + 0.03:
                            continue
                        else:
                            weight *= math.exp((sheet - dt) / 0.006)
                        signal[m, i, 0] += weight
                        signal[m, i, 1] += weight * strength
                        signal[m, i, 2] += weight * lobe
            px = qx
            py = qy
            d = end
            u = x
            v = y


def depth_buffer(vertices, faces, camera, size, *, hit=None):
    fx, fy, cx, cy = camera
    m = np.array([[fx, 0, -cx, 0], [0, fy, -cy, 0], [0, 0, -1, 0]], float)
    # Clip triangles completely outside the gate ahead of rasterization.
    v = np.asarray(vertices)
    d = -v[:, 2]
    if np.any(d <= 0):
        raise ValueError("Occluder outside near plane")
    x = fx * v[:, 0] / d + cx
    y = fy * v[:, 1] / d + cy
    h, w = size
    reject = np.zeros(len(faces), bool)
    for mask in (x < 0, x >= w, y < 0, y >= h):
        reject |= mask[faces].all(axis=1)
    f = faces[~reject]
    front = np.full(size, 1.0e4, dtype="f")
    if len(f):
        uv, idx, weights = raster(v, f, m, size)
        front[uv[:, 1], uv[:, 0]] = (weights * d[f[idx]]).sum(1)
        if hit is not None:
            hit(uv, np.flatnonzero(~reject)[idx], weights, front, camera)
    elif hit is not None:
        # Clear the previous exposure when the entire character leaves frame.
        hit(
            np.empty((0, 2), int),
            np.empty(0, int),
            np.empty((0, 3), "f"),
            front,
            camera,
        )
    return front


def signals(bundle, faces, size, *, seed=1705, fast=True, hit=None):
    h, w = size
    mat = bundle["projection"]
    camera = np.float32(
        [
            w * 0.5 * mat[0, 0],
            -h * 0.5 * mat[1, 1],
            w * 0.5 * (1 - mat[0, 2]) - 0.5,
            h * 0.5 * (1 + mat[1, 2]) - 0.5,
        ]
    )
    depth = depth_buffer(bundle["body"], faces, camera, size, hit=hit)
    signal = np.zeros((h, w, 4), "f")
    signal[:, :, 3] = 1.0e4
    rng = np.random.default_rng(seed)
    if fast:
        from numba import njit

        if not hasattr(_walk, "jit"):
            _walk.jit = njit(cache=True)(_walk)
        walk = _walk.jit
    else:
        walk = _walk
    for n in sorted(k[6:] for k in bundle.keys() if k.startswith("strand")):
        p = bundle["strand" + n]
        r = bundle["radius" + n]
        if (
            p.shape != r.shape + (3,)
            or not np.isfinite(p).all()
            or np.any(p[:, :, 2] >= 0)
        ):
            raise ValueError("Invalid guide projection")
        walk(p, r, camera, depth, signal, rng.normal(size=len(p)).astype("f"))
    return signal[:, :, :3]


def resolve(plate, signal, *, gain=1.0, cool=0.64, fringe=0.0):
    """Return a display-space BGR plate. Leave uncovered pixels unchanged."""
    import cv2 as cv

    if signal.shape != plate.shape or not np.isfinite(signal).all():
        raise ValueError("Inconsistent gate")
    color = plate.astype("f")
    mask = signal[:, :, 0]
    energy = np.clip(1.0 - np.exp(-mask * 13.8), 0.0, 1.0)

    def low(v, s):
        return cv.GaussianBlur(v, (0, 0), s)

    den = mask + 0.065
    # Preserve chromatic relationships at the lamp while avoiding the
    # amber plastic response of grazing lobes in low-sample hair.
    color0 = color.mean(2)
    base = color + (color0[:, :, None] - color) * cool
    irradiance = low(color0, 3.0)
    d = (signal[:, :, 1] + 0.65 * signal[:, :, 2]) / den
    contrast = d - low(d, 2.8)
    detail = np.clip(
        0.29 * contrast + 0.215 * np.tanh((mask - low(mask, 3.3)) / 0.38), -0.53, 0.8
    )
    # Separate chroma over neighboring fibers, while the per-strand
    # contrast is band-limited to keep tiny glints stable in motion.
    strength = energy * gain
    contrast = 0.72 * contrast + 0.28 * low(contrast, 0.68)
    texture = base * (1.0 + detail[:, :, None]) + (
        np.clip(irradiance, 0, 95) ** 0.5 * 1.52 + 8.4
    )[:, :, None] * np.maximum(0.0, contrast[:, :, None] + 0.32)
    result = color + (texture - color) * strength[:, :, None]
    if fringe:
        # Sparse tips carry far less coverage than the dense crown. Use two
        # optical lengths and a local irradiance floor for backlit dark locks.
        # Never extend the filter past the projected fibers.
        coverage = -np.expm1(-mask * 46.0)
        thin = coverage * (1.0 - 0.47 * energy)
        axis = (signal[:, :, 1] + 0.57 * signal[:, :, 2]) / (0.008 + mask)
        tangent = axis - low(axis, 2.61)
        bands = coverage - low(coverage, 1.84)
        response = 0.67 * tangent + 0.33 * low(tangent, 0.57) - 0.28 * bands
        spec = (9.0 + np.sqrt(irradiance.clip(0.0, 135.0)) * 3.23) * response
        detail = spec + np.maximum(0.0, response) * 12.3 + 4.8 * (axis - 0.19)
        result += (gain * fringe * thin * detail.clip(-22.0, 38.0))[:, :, None]
    return result
