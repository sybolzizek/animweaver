"""Matched-view and known-correspondence controls for offline experiments."""

import numpy as np
import cv2
from .triangle_feedback import raster
from .relief import _frame
from .projection import project_camera


def view_buffer(vertices, faces, camera, mask):
    """Visible positions in world space and axial depth. Mask out occluding layers."""
    mask = np.asarray(mask, bool)
    xy, ids, w = raster(vertices, faces, camera, mask.shape)
    ix = tuple(xy.T[::-1])
    p = np.zeros((*mask.shape, 3))
    p[ix] = np.einsum("ni,nij->nj", w, vertices[faces[ids]])
    depth = np.full(mask.shape, np.nan)
    depth[ix] = p[ix] @ _frame(camera)[2]
    depth[~mask] = np.nan
    return camera, p, depth


def cross_project(source, dest, tolerance):
    """Destination pixels -> source xy. Require bilinear visibility and depth agreement."""
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("expected a positive world-space tolerance")
    m, _, z = source
    _, p, depth = dest
    valid = np.isfinite(depth)
    uv = np.full((*valid.shape, 2), -1.0, np.float32)
    uv[valid] = project_camera(p[valid], m)[0]
    measured = cv2.remap(z, uv, None, cv2.INTER_LINEAR, borderValue=float("nan"))
    valid &= np.isfinite(measured) & (np.abs(measured - p @ _frame(m)[2]) <= tolerance)
    uv[~valid] = -1
    return uv, valid


def band_residual(a, b, mask, sigma=6.0):
    """Masked log intensity residual after removing slowly varying illumination."""
    mask = np.asarray(mask, bool)
    if a.shape != b.shape or a.shape != mask.shape or sigma <= 0:
        raise ValueError("expected equally sized grayscale images and mask")
    delta = np.log(np.maximum(a.astype(float), 0) + 4) - np.log(
        np.maximum(b.astype(float), 0) + 4
    )

    def blur(v):
        return cv2.GaussianBlur(v, (0, 0), sigma)

    result = abs(
        delta - blur(delta * mask) / np.maximum(blur(mask.astype(float)), 1e-9)
    )
    return np.where(mask, result, np.nan)


def exchange(a, b, weight):
    """Paired counterfactuals in a common frame, with identical transition zones."""
    w = np.asarray(weight, float)
    if (
        a.shape != b.shape
        or a.shape[:2] != w.shape
        or a.ndim != 3
        or not np.isfinite(w).all()
        or w.min() < 0
        or w.max() > 1
    ):
        raise ValueError("expected matched images and unit weights")
    delta = w[..., None] * (b.astype(float) - a)
    return tuple(
        np.rint(v).clip(0, 255).astype(np.uint8) for v in (a + delta, b - delta)
    )


def material_error_maps(reference, candidate, faces, camera, shape, *, units=1.0):
    """Compare corresponding points at reference pixels, even when a candidate slides.

    Both meshes must have identical vertex indexing. Nonhits are NaN. These
    fields measure material error, not visible depth or silhouette coverage.
    """
    from .sheet import _normals

    p = np.asarray(reference, float)
    q = np.asarray(candidate, float)
    f = np.asarray(faces)
    if p.shape != q.shape or not np.isfinite([p, q]).all():
        raise ValueError("expected finite meshes with common indexing")
    xy, ids, w = raster(p, f, camera, shape)
    if not len(ids):
        raise ValueError("no visible reference surface")

    def sample(field):
        return np.einsum("ni,nij->nj", w, field[f[ids]])

    err = material_error(sample(p), sample(q), sample(_normals(p, f)), units=units)
    maps = {}
    for key, values in err.items():
        field = np.full(shape, np.nan)
        field[tuple(xy.T[::-1])] = values
        maps[key] = field
    return maps


def material_error(rest_points, candidate_points, normals, *, units=1.0):
    """Per-sample distances at known material correspondences in a common frame."""
    x, y, n = [np.asarray(v, float) for v in (rest_points, candidate_points, normals)]
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or not len(x)
        or y.shape != x.shape
        or n.shape != x.shape
        or not np.isfinite([x, y, n]).all()
        or not np.isfinite(units)
        or units <= 0
    ):
        raise ValueError(
            "expected finite corresponding XYZ samples, normals and positive scale"
        )
    length = np.linalg.norm(n, axis=1)
    if (length < 1e-10).any():
        raise ValueError("undefined sample normal")
    n = n / length[:, None]
    delta = (y - x) * units
    signed = (n * delta).sum(1)
    tangent = delta - n * signed[:, None]
    return dict(
        point=np.linalg.norm(delta, axis=1),
        plane=abs(signed),
        tangent=np.linalg.norm(tangent, axis=1),
    )


def surface_error(truth, candidate, faces, regions, *, units=1.0):
    """Known correspondences. Distinguish tangential slip from local plane error."""
    from .sheet import _normals

    x, y = np.asarray(truth, float), np.asarray(candidate, float)
    if (
        x.shape != y.shape
        or x.ndim != 2
        or x.shape[1] != 3
        or not np.isfinite(x + y).all()
        or not np.isfinite(units)
        or units <= 0
    ):
        raise ValueError("expected matching finite points and positive scale")
    n = _normals(x, faces)
    delta = (y - x) * units
    plane = np.abs(np.sum(delta * n, axis=1))
    dist = np.linalg.norm(delta, axis=1)
    angle = np.degrees(
        np.arccos(np.clip(np.sum(n * _normals(y, faces), axis=1), -1, 1))
    )
    out = {}
    for key, mask in regions.items():
        keep = np.asarray(mask)
        if keep.dtype != bool or keep.shape != (len(x),) or not keep.any():
            raise ValueError("expected nonempty vertex selection")
        out[key] = {"n": int(keep.sum())}
        for label, values in [("point", dist), ("plane", plane), ("normal_deg", angle)]:
            out[key][label] = np.percentile(values[keep], [50, 95]).tolist()
    return out


def profile_error(reference, candidate, camera, rows, *, side):
    """Compare outer silhouettes of two (vertices, triangles) pairs in pixels.

    Positive errors extend outside the reference on either side. Missing
    scanlines remain NaN and are reported separately. Both meshes should
    contain only the intended surface, with no unrelated foreground layers.
    """
    from .graph import _graph
    from .graph_fit import section_matches
    from .sliding import NoVisibleEdge

    y = np.asarray(rows, float)
    if (
        side not in ("left", "right")
        or y.ndim != 1
        or not len(y)
        or not np.isfinite(y).all()
        or np.any(np.diff(y) <= 0)
    ):
        raise ValueError("expected increasing scanlines and left or right side")
    sign = 1.0 if side == "right" else -1.0
    lines = np.column_stack((np.zeros_like(y), y))
    directions = np.tile([sign, 0.0], (len(y), 1))

    def profile(mesh):
        p, _, edges, _ = _graph(*mesh)
        out = np.full(len(y), np.nan)
        try:
            idx, pairs, weights = section_matches(p, edges, camera, lines, directions)
        except NoVisibleEdge:
            return out
        sample = (p[pairs] * weights[:, :, None]).sum(1)
        out[idx] = project_camera(sample, camera)[0][:, 0]
        return out

    ref = profile(reference)
    cur = profile(candidate)
    signed = sign * (cur - ref)
    valid = np.isfinite(signed)
    if not valid.any():
        raise ValueError("no common silhouette samples")
    return dict(
        rows=y,
        reference=ref,
        candidate=cur,
        signed_px=signed,
        valid=valid,
        missing_reference=int(np.isnan(ref).sum()),
        missing_candidate=int(np.isnan(cur).sum()),
        absolute_px=np.percentile(np.abs(signed[valid]), [50, 95]).tolist(),
    )
