"""Rectified single-view relief with a metric span supplied by the production.

Local +X goes right, +Y up, +Z out of the support. Only the observed side is
solved. No hidden volume or real-world depth can be inferred from one image.
"""

from pathlib import Path

import cv2
import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from .asset_adaptive import lighting, split
from .reference_bake import material_fields
from .reference_fields import bands
from .surface_fields import field_range


def _evidence(raw):
    z, n, c = (
        np.asarray(raw[k], dtype="f") for k in ("depth", "normals", "confidence")
    )
    if (
        z.ndim != 2
        or min(z.shape) < 16
        or n.shape != z.shape + (3,)
        or c.shape != z.shape
    ):
        raise ValueError("need aligned depth, camera normals and confidence")
    valid = (
        np.isfinite(z)
        & (z > 1e-6)
        & np.isfinite(n).all(2)
        & np.isfinite(c)
        & (c > 0.05)
    )
    if valid.mean() < 0.12:
        raise ValueError("insufficient visible surface")
    if not valid.all():
        near = tuple(
            distance_transform_edt(~valid, return_distances=False, return_indices=True)
        )
        z, n = z[near], n[near]
    return z, n, np.where(valid, np.clip(c, 0, 1), 0)


def _base(inv, conf, mode):
    """Reject the inferred camera tilt without removing the depth of a central subject."""
    h, w = inv.shape
    y, x = np.mgrid[-1 : 1 : complex(h), -1 : 1 : complex(w)].astype("f")
    margin = abs(x) > 0.93
    if mode == "edges":
        # Remove affine tilt before smoothing. Otherwise the filter bends a
        # linear ramp at the ends and that residual fills the relief range.
        plane = _base(inv, conf, "plane")
        error = inv - plane
        med = []
        pos = []
        for side in (x < 0, x > 0):
            take = margin & side
            pos.append(np.median(x[take]))
            data = error[take].reshape(h, -1)
            med.append(gaussian_filter(np.median(data, 1), max(h * 0.036, 1))[:, None])
        t = (x - pos[0]) / (pos[1] - pos[0])
        return plane + med[0] * (1 - t) + med[1] * t
    if mode != "plane":
        raise ValueError("support must be 'plane' or 'edges'")
    a = np.stack((x, y, np.ones_like(x)), 2)
    z = inv[::4, ::4].ravel()
    A = a[::4, ::4].reshape(-1, 3)
    c = conf[::4, ::4].ravel()
    if (
        np.count_nonzero(c) < max(3, len(c) * 0.08)
        or np.linalg.matrix_rank(A[c > 0]) < 3
    ):
        good = np.flatnonzero(conf)
        good = good[np.linspace(0, len(good) - 1, min(len(good), 65536), dtype=int)]
        z, A, c = inv.ravel()[good], a.reshape(-1, 3)[good], conf.ravel()[good]
    keep = c > 0
    z, A, c = z[keep], A[keep], c[keep]
    wt = c
    for _ in range(6):
        beta = np.linalg.lstsq(A * wt[:, None], z * wt, rcond=None)[0]
        d = z - A @ beta
        wt = c / np.hypot(1, d / max(1e-7, 1.8 * np.median(abs(d))))
    return a @ beta


def integrate(anchor, dy, dx, stiffness):
    """Screened Poisson on a regular grid. Free boundaries, no wrap between edges."""
    if not np.isfinite(stiffness) or stiffness <= 0:
        raise ValueError("positive screen stiffness required")
    anchor, dy, dx = (np.asarray(a, dtype="f") for a in (anchor, dy, dx))
    if anchor.ndim != 2 or dy.shape != anchor.shape or dx.shape != anchor.shape:
        raise ValueError("slopes must match the height field")
    h, w = anchor.shape
    rhs = anchor * stiffness
    fy = 0.5 * (dy[:-1] + dy[1:])
    fx = 0.5 * (dx[:, :-1] + dx[:, 1:])
    rhs[:-1] -= fy
    rhs[1:] += fy
    rhs[:, :-1] -= fx
    rhs[:, 1:] += fx

    def eig(n):
        return 4 * np.sin(np.arange(n, dtype="f") * (np.pi / (2 * n))) ** 2

    return idctn(
        dctn(rhs, norm="ortho") / (stiffness + eig(h)[:, None] + eig(w)), norm="ortho"
    )


def solve(raw, size, travel, *, support="edges"):
    """MoGe depth is away-positive. Confidence blends observed and prior slopes."""
    z, n, c = _evidence(raw)
    if (
        len(size) != 2
        or not np.isfinite([*size, travel]).all()
        or min(*size, travel) <= 0
    ):
        raise ValueError("need positive finite span and relief in metres")
    inv = 1 / z
    residual = inv - _base(inv, c, support)
    lo, hi = np.percentile(residual[c > 0.05], [1, 99])
    if hi - lo < 1e-6:
        anchor = np.zeros_like(residual)
    else:
        anchor = np.clip((residual - lo) / (hi - lo), 0, 1) * travel
    anchor = gaussian_filter(anchor, 0.85)
    slope = -n[:, :, :2] / np.maximum(0.24, -n[:, :, 2:])
    slope -= np.median(slope[c > 0.05], axis=0)
    slope *= np.array(size) / (np.array(z.shape[::-1]) - 1)
    # Retain coarse steps at depth discontinuities. Integrate normals on continuous patches.
    dy, dx = np.gradient(anchor)
    trust = c * field_range(-n[:, :, 2], 0.14, 0.68)
    trust *= 1 - field_range(np.hypot(dx, dy) * max(z.shape) / max(size), 0.72, 2.6)
    dx += (slope[:, :, 0] - dx) * trust
    dy += (slope[:, :, 1] - dy) * trust
    field = integrate(anchor, dy, dx, 0.012)
    return np.clip(field, 0, travel).astype("f")


def tessellate(height, size, *, pitch, error, levels=2):
    """Split edges at creases and where linear interpolation loses measured relief."""
    height = np.asarray(height, dtype="f")
    if (
        len(size) != 2
        or height.ndim != 2
        or min(height.shape) < 2
        or not np.isfinite(height).all()
        or not np.isfinite([*size, pitch, error]).all()
        or min(*size, pitch, error) <= 0
        or not isinstance(levels, (int, np.integer))
        or not 0 <= levels <= 4
    ):
        raise ValueError("invalid pitch, error or level count")
    nx, ny = np.maximum(3, np.ceil(np.asarray(size) / pitch).astype(int) + 1)
    if nx * ny > 1_000_000:
        raise ValueError("initial grid too large")
    v, u = np.mgrid[0 : 1 : complex(ny), 0 : 1 : complex(nx)]
    uv = np.stack([u, v], -1).reshape(-1, 2)
    i = np.arange(len(uv)).reshape(ny, nx)[:-1, :-1].ravel()
    faces = np.vstack([np.c_[i, i + 1, i + nx + 1], np.c_[i, i + nx + 1, i + nx]])

    def sample(x):
        return map_coordinates(
            height,
            np.array(
                [(1 - x[:, 1]) * (len(height) - 1), x[:, 0] * (height.shape[1] - 1)]
            ),
            order=1,
            mode="nearest",
        )

    for _ in range(levels):
        e = np.unique(
            np.sort(
                np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]),
                axis=1,
            ),
            axis=0,
        )
        ids = uv[e].mean(1)
        end = sample(uv)[e]
        marked = (abs(sample(ids) - end.mean(1)) > error) | (
            abs(end[:, 0] - end[:, 1]) > pitch * 0.38
        )
        if not marked.any():
            break
        if marked.sum() + len(uv) > 1_500_000:
            raise ValueError("mesh exceeds budget, raise pitch or error")
        uv, faces = split(uv, faces, e, marked)
    return (
        np.c_[(uv - 0.5) * size, sample(uv)].astype("f"),
        faces.astype("i"),
        uv.astype("f"),
    )


def build(
    rgb,
    raw,
    size,
    travel,
    directory,
    *,
    pitch,
    error,
    roughness=0.44,
    support="edges",
    levels=2,
):
    """Write registered geometry and tangent-space maps. RGB is an aligned byte image."""
    z, n, c = _evidence(raw)
    if (
        rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[-1] != 3
        or abs(np.log((rgb.shape[0] / rgb.shape[1]) / (z.shape[0] / z.shape[1]))) > 0.02
    ):
        raise ValueError("RGB must be uint8 and aligned to the geometry field")
    out = Path(directory)
    out.mkdir(exist_ok=True, parents=True)

    def resize(a, shape):
        return cv2.resize(a, shape[:2][::-1], interpolation=cv2.INTER_LINEAR)

    height = solve(raw, size, travel, support=support)
    diffuse, light = lighting(resize(rgb, z.shape).astype("f") / 255, n, c)
    clean = np.clip(
        rgb / resize(light, rgb.shape)[..., None] ** (1 / 2.2), 0, 255
    ).astype("uint8")
    confidence = resize(c, rgb.shape)
    stable = c > 0.3
    tone = np.median(diffuse[stable if stable.any() else c > 0.05], axis=0)
    priors = material_fields(
        clean,
        np.ones_like(confidence, bool),
        resize(n, rgb.shape),
        confidence,
        tone=tone,
        roughness=roughness,
    )
    _, local, fine, _, _ = bands(clean, confidence, 7)
    relief = np.clip(local, -0.5, 0.35) * min(0.006, travel * 0.13)
    if support == "plane":
        # Dark continuous seams below pavement, suppress isolated albedo flecks.
        gray = clean.mean(2) / 255
        groove = 1 - field_range(gaussian_filter(gray, 1.05), 0.10, 0.24)
        relief -= groove * travel * 0.65
    height += resize(gaussian_filter(relief, 1.15), height.shape)
    height = np.clip(height, 0, travel)
    p, f, uv = tessellate(height, size, pitch=pitch, error=error, levels=levels)
    np.savez_compressed(out / "surface.npz", p=p, f=f, uv=uv, size=size, travel=travel)
    # Do not put macro displacement on the shading normal twice.
    detail = relief - gaussian_filter(relief, 2.1) + 0.0016 * (priors[:, :, 4] - 0.5)
    spacing = np.asarray(size)[::-1] / rgb.shape[:2]
    gy, gx = np.gradient(detail, *spacing)
    normal = np.stack([-gx, gy, np.ones_like(gx)], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)

    def save(name, data):
        if data.ndim == 3:
            data = data[..., ::-1]
        if not cv2.imwrite(
            str(out / (name + ".png")),
            np.clip(data * 255 + 0.5, 0, 255).astype("uint8"),
        ):
            raise OSError(name)

    save("diff", 0.84 * clean / 255 + 0.16 * priors[:, :, :3])
    save("rough", np.clip(priors[:, :, 3] - 0.07 * np.tanh(local * 4), 0.1, 0.86))
    save("nor_gl", normal * 0.5 + 0.5)
    return {
        "vertices": len(p),
        "triangles": len(f),
        "depth_mm": (np.percentile(p[:, 2], [2, 50, 98]) * 1000).round(2).tolist(),
        "confidence": round(float(c.mean()), 3),
    }


def meter(
    reference,
    render,
    reference_mask,
    render_mask,
    *,
    quantiles=(0.25, 0.5, 0.75),
    bound=2.0,
):
    """Robust scalar exposure suggestion for matching surface samples, in stops.

    Masks may have different shapes and must identify the same kind of material.
    Assumes sRGB footage. A display transform may change the gain in a final render.
    """

    def sample(image, mask):
        select = np.asarray(mask, bool)
        if (
            select.shape != image.shape[:2]
            or image.dtype != np.uint8
            or image.shape != (*select.shape, 3)
            or select.sum() < 10
        ):
            raise ValueError("need registered RGB samples")
        x = image[select] / 255.0
        linear = np.where(x < 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
        return np.quantile(linear @ [0.2126, 0.7152, 0.0722], quantiles)

    a, b = sample(reference, reference_mask), sample(render, render_mask)
    if not np.isfinite(bound) or bound < 0 or not len(a):
        raise ValueError("bad exposure bounds")
    return float(np.clip(np.median(np.log2((0.004 + a) / (0.004 + b))), -bound, bound))


def frame_vertical(
    points,
    pixels,
    size,
    seed,
    *,
    weights=1.0,
    sensor=36.0,
    tolerance=5.0,
    lens_range=(14.0, 100.0),
    shift_limit=0.25,
    travel=None,
):
    """Fit a level architectural camera to world anchors and a reference composition.

    size is (width, height) in pixels with origin at top left. The seed contains
    world XYZ, heading in radians from +X towards +Y, lens mm and vertical
    shift as a fraction of film width. The same units work in Blender with
    horizontal sensor fit. Return fitted parameters and pixel residuals per pin.
    """
    from scipy.optimize import least_squares
    from .surface_edit.projection import project_camera

    p, target, start = (np.asarray(v, float) for v in (points, pixels, seed))
    w, h = size
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or len(p) < 4
        or target.shape != (len(p), 2)
        or start.shape != (6,)
        or not all(np.isfinite(v).all() for v in (p, target, start))
        or min(w, h, sensor, tolerance, shift_limit, lens_range[0]) <= 0
        or lens_range[0] >= lens_range[1]
    ):
        raise ValueError("need measured world anchors, pixel matches and a camera seed")
    wt = np.broadcast_to(np.asarray(weights, float), (len(p),))
    if np.any(wt < 0) or not np.isfinite(wt).all() or np.count_nonzero(wt) < 4:
        raise ValueError("need four weighted anchors")
    selected = wt > 0
    p, target, wt = p[selected], target[selected], wt[selected, None]
    if np.linalg.matrix_rank(p - p.mean(0)) < 2:
        raise ValueError("collinear anchors")
    extent = np.median(np.linalg.norm(p - start[:3], axis=1))
    travel = extent if travel is None else float(travel)
    if not 0 < travel < np.inf:
        raise ValueError("invalid camera travel")

    def camera(x):
        c, s = np.cos(x[3]), np.sin(x[3])
        f = w * x[4] / sensor
        basis = np.array([[s, -c, 0.0], [0.0, 0.0, -1.0], [c, s, 0.0]])
        k = np.array([[f, 0, w / 2], [0, f, h / 2 + w * x[5]], [0, 0, 1.0]])
        m = k @ basis
        return np.column_stack((m, -m @ x[:3]))

    def residual(x):
        m = camera(x)
        depth = p @ m[2, :3] + m[2, 3]
        # Keep the search differentiable even when a trial step passes the wall.
        q = (p @ m[:2, :3].T + m[:2, 3]) / np.maximum(depth[:, None], 0.001)
        return ((q - target) * np.sqrt(wt)).ravel()

    limits = (
        np.r_[start[:3] - travel, start[3] - np.pi / 2, lens_range[0], -shift_limit],
        np.r_[start[:3] + travel, start[3] + np.pi / 2, lens_range[1], shift_limit],
    )
    fit = least_squares(
        residual, start, bounds=limits, x_scale="jac", loss="soft_l1", f_scale=tolerance
    )
    if not fit.success or np.linalg.matrix_rank(fit.jac) < 6:
        raise ValueError("underdetermined view")
    projected, _ = project_camera(p, camera(fit.x))
    return fit.x, projected - target
