"""Depth-tested UV material projection from calibrated reference observations."""

import numpy as np
from scipy.ndimage import distance_transform_edt

from .reference_shape import visibility, zbuffer
from .reference_volume import normals
from .surface_edit.triangle_feedback import raster
from .reference_fields import bands
from .portrait_run.reflectance import normalize


def material_fields(rgb, mask, camera_normals, confidence, *, tone, roughness=0.55):
    """Convert image evidence to diffuse, roughness and band-limited height priors."""
    support = np.asarray(mask, float) * np.asarray(confidence, float)
    tone = np.asarray(tone, float)
    _, local, fine, rms, weight = bands(rgb, support, 9)
    try:
        gain = normalize(rgb, camera_normals, support, radius=14)[..., :3]
    except ValueError:
        gain = np.repeat(np.clip(local[..., None], -0.25, 0.2), 3, axis=2)
    # Preserve high-frequency material evidence without encoding large cast shadows.
    detail = np.clip(fine, -0.22, 0.22)
    # Bright, desaturated peaks on a dark material are ambiguous lighting evidence.
    # Reduce their influence on base color and height without deleting seams.
    color_image = np.asarray(rgb, float) / 255
    luminance = color_image.mean(2)
    saturation = np.ptp(color_image, axis=2) / np.maximum(color_image.max(2), 0.04)
    valid = support > 0.35
    highlight = np.zeros_like(luminance)
    if valid.sum() > 30:
        median = np.median(luminance[valid])
        spread = max(0.04, np.percentile(luminance[valid], 90) - median)
        saturation_mid = np.median(saturation[valid])
        high = np.clip((luminance - median - spread * 0.55) / spread, 0, 1)
        achromatic = np.clip((saturation_mid + 0.06 - saturation) / 0.25, 0, 1)
        highlight = high * (0.4 + 0.6 * achromatic)
    color = np.clip(
        tone
        * np.exp(
            gain * (1 - 0.76 * highlight[..., None]) * 0.98
            + detail[..., None] * (1 - 0.6 * highlight[..., None]) * 0.55
        ),
        0,
        1,
    )
    gloss = np.clip(
        roughness + 0.22 * np.clip(rms, 0, 0.22) - 0.025 * np.tanh(local * 3), 0.3, 0.88
    )
    height = np.clip(0.5 + detail * (1 - 0.68 * highlight) * 1.45, 0.16, 0.84)
    return np.dstack([color, gloss, height, weight]).astype("f")


def bake(
    points,
    faces,
    uv,
    observations,
    *,
    size=1024,
    tolerance=0.004,
    tone=(0.2, 0.18, 0.16),
    roughness=0.55,
    defaults=None,
):
    """Rasterize per-corner UVs, reject hidden reference pixels and blend channels.

    Each observation is (View, HxWx6 material field, priority). The final field
    channel is trust. Material color is in sRGB and other channels are linear.
    """
    p, f = np.asarray(points, float), np.asarray(faces, int)
    u = np.asarray(uv, float)
    if u.shape != (len(f), 3, 2) or size < 64 or tolerance <= 0 or not observations:
        raise ValueError("invalid UV material projection")
    uv_points = np.c_[u.reshape(-1, 2), np.zeros(len(f) * 3)]
    uv_faces = np.arange(len(uv_points)).reshape(-1, 3)
    camera = np.array(
        [[size - 1, 0, 0, 0], [0, 1 - size, 0, size - 1], [0, 0, 0, 1]], float
    )
    xy, ix, bary = raster(uv_points, uv_faces, camera, (size, size))
    ni = normals(p, f)
    surface = (p[f[ix]] * bary[..., None]).sum(1)
    normal = (ni[f[ix]] * bary[..., None]).sum(1)
    normal /= np.maximum(1e-10, np.linalg.norm(normal, axis=1, keepdims=True))
    base = np.array([*tone, roughness, 0.5] if defaults is None else defaults)
    count = len(base)
    accumulated = np.zeros((len(xy), count))
    weight = np.zeros(len(xy))
    contributors = np.zeros(len(xy), dtype=np.int32)
    for view, fields, priority in observations:
        if fields.shape != view.mask.shape + (count + 1,):
            raise ValueError("expected calibrated material channels")
        depth = zbuffer(p, f, view)
        # Query in chunks to keep memory independent of atlas resolution.
        for start in range(0, len(xy), 65536):
            sl = slice(start, start + 65536)
            w = visibility(surface[sl], normal[sl], view, depth, tolerance=tolerance)
            sample = view.sample(fields, surface[sl])
            w *= sample[:, -1] * priority
            accumulated[sl] += sample[:, :count] * w[:, None]
            weight[sl] += w
            contributors[sl] += w > 0.012
    valid = weight > 0.012
    if not valid.any():
        raise ValueError("no visible source texels")
    material = np.zeros((size, size, count), dtype="f")
    truth = np.zeros((size, size), bool)
    indices = xy[valid]
    material[indices[:, 1], indices[:, 0]] = accumulated[valid] / weight[valid, None]
    truth[indices[:, 1], indices[:, 0]] = True
    distance, nearest = distance_transform_edt(~truth, return_indices=True)
    material = material[tuple(nearest)]
    fade = np.exp(-np.square(distance / (size * 0.09)))[..., None]

    material = base + (material - base) * fade
    support = np.zeros((size, size), dtype="f")
    support[xy[:, 1], xy[:, 0]] = np.clip(weight, 0, 1)
    return (
        material.astype("f"),
        support,
        dict(
            covered=int(valid.sum()), chart_texels=len(xy), fraction=float(valid.mean()), multi_view=int((contributors >= 2).sum())
        ),
    )


def grid_uv(faces, rows, columns, *, closed):
    """Per-corner UV for row-major meshes, with an explicit wrap seam."""
    f = np.asarray(faces, int)
    if f.min() < 0 or f.max() >= rows * columns:
        raise ValueError("faces outside chart")
    r, c = f // columns, f % columns
    u = c / (columns if closed else columns - 1)
    if closed:
        seam = np.ptp(u, axis=1) > 0.5
        u = np.where(seam[:, None] & (u < 0.5), u + 1, u)
    return np.stack([u, r / (rows - 1)], axis=2)


def bake_normals(
    points, faces, uv, observations, *, size=1024, tolerance=0.004, strength=0.65
):
    """Bake observed camera normals as a bounded tangent-space normal atlas."""
    p, f = np.asarray(points, float), np.asarray(faces, int)
    u = np.asarray(uv, float)
    if u.shape != (len(f), 3, 2) or not 0 <= strength <= 1 or not observations:
        raise ValueError("invalid tangent-space atlas")
    uvp = np.c_[u.reshape(-1, 2), np.zeros(len(f) * 3)]
    camera = np.array(
        [[size - 1, 0, 0, 0], [0, 1 - size, 0, size - 1], [0, 0, 0, 1]], float
    )
    xy, ix, bary = raster(uvp, np.arange(len(uvp)).reshape(-1, 3), camera, (size, size))
    pp = p[f[ix]]
    surface = (pp * bary[..., None]).sum(1)
    ni = normals(p, f)
    n = (ni[f[ix]] * bary[..., None]).sum(1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-10)
    du = u[ix, 1:] - u[ix, :1]
    e = pp[:, 1:] - pp[:, :1]
    det = du[:, 0, 0] * du[:, 1, 1] - du[:, 1, 0] * du[:, 0, 1]
    tangent = (e[:, 0] * du[:, 1, 1, None] - e[:, 1] * du[:, 0, 1, None]) * np.sign(
        det[:, None]
    )
    tangent -= n * (tangent * n).sum(1, keepdims=True)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-10)
    bitangent = np.cross(n, tangent) * np.sign(det[:, None])
    acc = np.zeros_like(n)
    wsum = np.zeros(len(n))
    for ob in observations:
        view = ob.view
        depth = zbuffer(p, f, view)
        frame = np.vstack(
            [
                view.camera[0, :3] / view.scale[0],
                view.camera[1, :3] / view.scale[1],
                -view.axis,
            ]
        )
        for start in range(0, len(n), 65536):
            sl = slice(start, start + 65536)
            w = visibility(surface[sl], n[sl], view, depth, tolerance=tolerance)
            q = view.sample(ob.normals, surface[sl]) @ frame
            q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-10)
            agree = (q * n[sl]).sum(1)
            w *= (
                view.sample(ob.confidence, surface[sl])
                * ob.priority
                * np.clip((agree - 0.25) / 0.65, 0, 1)
            )
            acc[sl] += q * w[:, None]
            wsum[sl] += w
    resultant = np.linalg.norm(acc, axis=1)
    target = acc / np.maximum(resultant[:, None], 1e-10)
    consistency = np.clip((resultant / np.maximum(wsum, 1e-10) - 0.55) / 0.45, 0, 1)
    blend = strength * (np.clip(wsum, 0, 1) * consistency)[:, None]
    target = n * (1 - blend) + blend * target
    target /= np.maximum(np.linalg.norm(target, axis=1, keepdims=True), 1e-10)
    color = np.column_stack(
        [(target * tangent).sum(1), (target * bitangent).sum(1), (target * n).sum(1)]
    )
    normal = np.zeros((size, size, 3), "f")
    source = np.zeros((size, size), bool)
    valid = wsum > 0.012
    where = xy[valid]
    normal[where[:, 1], where[:, 0]] = color[valid] * 0.5 + 0.5
    source[where[:, 1], where[:, 0]] = True
    neutral = np.array([0.5, 0.5, 1.0])
    if not valid.any():
        return np.broadcast_to(neutral, (size, size, 3)).copy()
    distance, nearest = distance_transform_edt(~source, return_indices=True)
    return (
        neutral
        + (normal[tuple(nearest)] - neutral)
        * np.exp(-np.square(distance / (size * 0.025)))[..., None]
    ).astype("f")
