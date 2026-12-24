"""Visibility-aware calibrated depth and normal fitting on a metric carrier."""

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .reference_volume import View, normals
from .surface_edit.triangle_feedback import raster
from .surface_edit.graph_fit import local_guard


def zbuffer(points, faces, view):
    """Return depth toward camera in world units; missing pixels are NaN."""
    camera = np.vstack([view.camera, [0, 0, 0, 1]])
    xy, ix, bary = raster(points, faces, camera, view.mask.shape)
    result = np.full(view.mask.shape, np.nan)
    result[xy[:, 1], xy[:, 0]] = (points[faces[ix]] @ view.axis * bary).sum(1)
    return result


def visibility(points, normal, view, depth, *, tolerance=0.004):
    """Fractional incidence, segmentation support and metric depth visibility."""
    xy = view.pixels(points)
    h, w = view.mask.shape
    i = np.rint(xy).astype(int)
    inside = (i[:, 0] >= 0) & (i[:, 0] < w) & (i[:, 1] >= 0) & (i[:, 1] < h)
    clipped = np.clip(i, [0, 0], [w - 1, h - 1])
    closest = depth[clipped[:, 1], clipped[:, 0]]
    gap = np.abs(closest - points @ view.axis)
    incidence = np.maximum(normal @ view.axis, 0)
    mask = view.sample(view.mask.astype(float), points)
    return (
        np.where(inside & np.isfinite(closest), np.clip(1 - gap / tolerance, 0, 1), 0)
        * incidence**2
        * mask
    )


@dataclass
class Observation:
    view: View
    depth: np.ndarray
    normals: np.ndarray
    confidence: np.ndarray
    priority: float = 1.0

    def __post_init__(self):
        depth = np.asarray(self.depth, float)
        normal = np.asarray(self.normals, float)
        confidence = np.asarray(self.confidence, float)
        shape = self.view.mask.shape
        if (
            depth.shape != shape
            or normal.shape != shape + (3,)
            or confidence.shape != shape
        ):
            raise ValueError("observation dimensions differ from calibrated view")
        if not np.isfinite(self.priority) or self.priority < 0:
            raise ValueError("expected nonnegative finite view priority")
        valid = (
            np.isfinite(depth) & np.isfinite(normal).all(2) & np.isfinite(confidence)
        )
        self.depth = np.where(valid, depth, 0)
        self.normals = np.where(valid[..., None], normal, 0)
        self.confidence = np.where(valid, np.clip(confidence, 0, 1), 0)


def _calibrate(raw, metric, weight, limit):
    """Robust positive slope fit. Poorly observed depth is downweighted."""
    keep = (weight > 0.12) & np.isfinite(raw) & np.isfinite(metric)
    if keep.sum() < 30:
        return np.zeros_like(raw), 0.0
    x, y, w = raw[keep], metric[keep], weight[keep]
    x0 = np.median(x)
    x = x - x0
    A = np.column_stack([x, np.ones(len(x))])
    beta = np.array([0.0, np.median(y)])
    for _ in range(4):
        B = A.T * w
        beta = np.linalg.lstsq(B @ A + np.eye(2) * 1e-10, B @ y, rcond=None)[0]
        if beta[0] <= 0:
            return np.zeros_like(raw), 0.0
        error = y - A @ beta
        w = weight[keep] / (1 + (error / max(limit, 1e-5)) ** 2)
    pred = (raw - x0) * beta[0] + beta[1]
    median_error = np.median(abs(y - A @ beta))
    trust = float(np.clip(1 - median_error / (3 * limit), 0.08, 1))
    return np.where(np.isfinite(pred), pred - metric, 0), trust


def fit(
    points,
    faces,
    observations,
    *,
    limit=0.012,
    mobility=None,
    silhouette=0.0,
    inset=0.0,
    outside_only=False,
    support=None,
    depth_weight=0.38,
    smoothing=0.32,
):
    """Integrate observed normal constraints along mesh edges and calibrated depth.

    The solve is scalar over the carrier's normal field. This keeps the existing
    mesh, UV and rig correspondence. Orthographic masks and occluded views are
    omitted pointwise and the original geometry guards the result.
    """
    p, f = np.asarray(points, float), np.asarray(faces, int)
    n = normals(p, f)
    m = (
        np.ones(len(p))
        if mobility is None
        else np.clip(np.asarray(mobility, float), 0, 1)
    )
    if m.shape != (len(p),) or limit <= 0 or not observations:
        raise ValueError("invalid carrier fitting parameters")
    if not np.isfinite([silhouette, inset]).all() or silhouette < 0:
        raise ValueError("invalid outline parameters")
    anchor_sum = np.zeros(len(p))
    anchor_weight = np.zeros(len(p))
    target_sum = np.zeros_like(p)
    target_weight = np.zeros(len(p))
    reports = []
    for observation in observations:
        v = observation.view
        buffer = zbuffer(p, f, v)
        weights = visibility(p, n, v, buffer, tolerance=max(0.0035, limit * 0.5))
        confidence = v.sample(observation.confidence, p)
        weights *= confidence * observation.priority
        raw = v.sample(observation.depth, p)
        metric = -(p @ v.axis)
        residual, trust = _calibrate(raw, metric, weights, limit)
        incidence = n @ v.axis
        anchor_sum += weights * trust * incidence * np.clip(-residual, -limit, limit)
        anchor_weight += weights * trust * incidence**2
        frame = np.vstack(
            [v.camera[0, :3] / v.scale[0], v.camera[1, :3] / v.scale[1], -v.axis]
        )
        target = v.sample(observation.normals, p) @ frame
        target /= np.maximum(np.linalg.norm(target, axis=1, keepdims=True), 1e-9)
        normal_weight = weights * np.clip(((target * n).sum(1) - 0.14) / 0.56, 0, 1)
        contour_count = 0
        if silhouette:
            from scipy.ndimage import distance_transform_edt

            # Only actual projected boundary samples, excluding internal creases.
            screen = v.sample(distance_transform_edt(np.isfinite(buffer)), p, fill=1e6)
            distance = v.field(p) + inset
            gy, gx = np.gradient(v.distance)
            gradient = v.sample(np.stack([gx, gy], axis=-1), p) @ v.camera[:, :3]
            gradient /= np.maximum(
                np.linalg.norm(gradient, axis=1, keepdims=True), 1e-9
            )
            slope = (gradient * n).sum(1)
            gate = np.clip(1 - screen / 4, 0, 1) * np.clip(
                1 - abs(incidence) / 0.60, 0, 1
            )
            gate *= np.clip((slope - 0.15) / 0.6, 0, 1) / (
                1 + (distance / (3 * limit)) ** 2
            )
            if outside_only:
                gate *= distance > 0
            gate *= silhouette * observation.priority
            anchor_sum -= gate * slope * np.clip(distance, -limit, limit)
            anchor_weight += gate * slope**2
            contour_count = int((gate > 0.005).sum())
        target_sum += target * normal_weight[:, None]
        target_weight += normal_weight
        reports.append(
            dict(
                visible=int((weights > 0.05).sum()),
                depth_trust=trust,
                contour=contour_count,
                normal_support=int((normal_weight > 0.05).sum()),
            )
        )
    target = target_sum / np.maximum(
        1e-9, np.linalg.norm(target_sum, axis=1, keepdims=True)
    )
    anchor = anchor_sum / np.maximum(anchor_weight, 1e-9)
    edges = np.unique(
        np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0
    )
    i, j = edges.T
    e = p[j] - p[i]
    en = (target[i] + target[j]) * 0.5
    en /= np.maximum(np.linalg.norm(en, axis=1, keepdims=True), 1e-9)
    w = np.sqrt(np.minimum(target_weight[i], target_weight[j]))
    left = (n[i] * en).sum(1)
    right = (n[j] * en).sum(1)
    row = np.arange(len(edges))
    # The scalar edge constraints are a discrete integration of the target tangent planes.
    J = sparse.coo_matrix(
        (np.r_[-left * w, right * w], (np.r_[row, row], np.r_[i, j])),
        shape=(len(edges), len(p)),
    ).tocsr()
    y = -np.sum(e * en, axis=1) * w
    D = sparse.coo_matrix(
        (np.r_[np.ones(len(i)), -np.ones(len(i))], (np.r_[row, row], np.r_[i, j])),
        shape=J.shape,
    ).tocsr()
    if not np.isfinite([depth_weight, smoothing]).all() or min(depth_weight, smoothing) < 0:
        raise ValueError("expected nonnegative finite integration weights")
    diag = 0.045 + 0.9 * (1 - m) ** 2 + depth_weight * anchor_weight
    lhs = J.T @ J + smoothing * (D.T @ D) + sparse.diags(diag)
    rhs = J.T @ y + depth_weight * anchor_weight * anchor
    delta = np.clip(spsolve(lhs.tocsc(), rhs), -limit, limit) * m
    if support is not None:
        # Positive signed clearance at the current carrier; do not move through it.
        gap = np.asarray(support, float)
        if gap.shape != (len(p),) or not np.isfinite(gap).all():
            raise ValueError("invalid clearance")
        delta = np.maximum(delta, np.clip(-gap, -limit, limit) * m)
    proposal = p + n * delta[:, None]
    q, keep = local_guard(
        p,
        f,
        p,
        proposal,
        area=0.5,
        stretch=(0.57, 1.7),
        min_normal_dot=0.48,
        repair_steps=3,
        projected_area=False,
    )
    return q, dict(
        views=reports,
        retained=float(keep.mean()),
        max_offset=float(np.linalg.norm(q - p, axis=1).max()),
    )


def segment_clearance(points, segments, radii):
    """Signed distance to a union of capsules defined by rig endpoints."""
    p = np.asarray(points, float)
    s = np.asarray(segments, float)
    if s.ndim != 3 or s.shape[1:] != (2, 3) or not len(s) or not np.isfinite(s).all():
        raise ValueError("invalid segments")
    r = np.broadcast_to(radii, (len(s),))
    if not np.isfinite(r).all() or np.any(r < 0):
        raise ValueError("invalid radii")
    gap = np.full(len(p), np.inf)
    for (a, b), radius in zip(s, r):
        line = b - a
        t = np.clip((p - a) @ line / max(line @ line, 1e-16), 0, 1)
        gap = np.minimum(
            gap, np.linalg.norm(p - a - t[:, None] * line, axis=1) - radius
        )
    return gap


def transfer_support(base, observed, faces, *, radius, mobility=None):
    """Transfer broad displacements only. Implicit diffusion uses physical lengths."""
    p = np.asarray(base, float)
    d = np.asarray(observed, float) - p
    f = np.asarray(faces, int)
    if (
        radius <= 0
        or not np.isfinite(radius)
        or not np.isfinite(d).all()
        or d.shape != p.shape
    ):
        raise ValueError("invalid support displacement")
    a, b, c = p[f].transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    mass = np.bincount(f.ravel(), np.repeat(areas / 3, 3), minlength=len(p))
    i = f.ravel()
    j = np.roll(f, -1, axis=1).ravel()
    w = np.repeat(areas / 3, 3) / np.maximum(np.sum((p[i] - p[j]) ** 2, axis=1), 1e-12)
    L = sparse.coo_matrix(
        (np.r_[w, w, -w, -w], (np.r_[i, j, i, j], np.r_[i, j, j, i])),
        shape=(len(p), len(p)),
    ).tocsc()
    mass = np.maximum(mass, 1e-14)
    solve = sparse.linalg.splu(sparse.diags(mass, format="csc") + radius**2 * L)
    for _ in range(2):
        d = solve.solve(mass[:, None] * d)
    if mobility is not None:
        d *= np.clip(np.broadcast_to(mobility, (len(p),)), 0, 1)[:, None]
    return local_guard(
        p,
        f,
        p,
        p + d,
        area=0.5,
        stretch=(0.57, 1.7),
        min_normal_dot=0.48,
        repair_steps=3,
        projected_area=False,
    )[0]
