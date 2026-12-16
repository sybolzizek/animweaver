"""Local registration of posed depth maps and optional mesh patch stereo."""

from itertools import combinations
import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree

from .projection import project_camera
from .reconstruction import DepthMap, _prepare, _rays, _sample
from .relief import _frame, _normalize


def _verified(reg, views, sigma):
    """Only use tracks verified by two separated rays with valid observations."""
    pts = np.asarray(reg["points"], float)
    if pts.ndim != 2 or pts.shape[1] != 3 or not np.isfinite(pts).all():
        raise ValueError("expected finite 3D ties")
    votes = {}
    for key, view in views.items():
        xy = np.asarray(reg["tracks"][key], float)
        if (
            xy.shape != (len(pts), 2)
            or np.isinf(xy).any()
            or np.any(np.isnan(xy).any(1) != np.isnan(xy).all(1))
        ):
            raise ValueError("expected one 2D observation per tie")
        seen = np.isfinite(xy).all(1)
        seen &= (pts @ view.camera[2, :3] + view.camera[2, 3]) > 0
        xy = np.where(seen[:, None], xy, 0.0)
        err = np.full(len(xy), np.inf)
        err[seen] = np.linalg.norm(
            project_camera(pts[seen], view.camera)[0] - xy[seen], axis=1
        )
        conf = _sample(view.confidence, xy)
        score = conf * (err < 3 * sigma) / (1 + (err / sigma) ** 2)
        votes[key] = (xy, _normalize(_rays(view.camera, xy)[1]), score)
    trust = {k: np.zeros(len(pts)) for k in views}
    for a, b in combinations(views, 2):
        _, u, wu = votes[a]
        _, v, wv = votes[b]
        sin = np.linalg.norm(np.cross(u, v), axis=1)
        w = np.sqrt(wu * wv) * np.clip((sin - 0.06) / 0.28, 0, 1)
        for k in (a, b):
            trust[k] = np.maximum(trust[k], w)
    return pts, votes, trust


def _local_affine(x, y, w, depth, tol):
    """Fit residual slope with an identity prior and robust local intercept."""
    residual = y - x
    wt = w.copy()
    for _ in range(3):
        total = wt.sum(1).clip(1e-12)
        mean = wt / total[:, None]
        cx = (mean * x).sum(1)
        cy = (mean * residual).sum(1)
        dx = x - cx[:, None]
        slope = (mean * dx * residual).sum(1) / ((mean * dx**2).sum(1) + tol**2)
        slope = slope.clip(-0.65, 1.0)
        err = residual - cy[:, None] - slope[:, None] * dx
        wt = w / (1 + (err / (0.6 * tol)) ** 2)
    dispersion = np.sqrt((mean * err**2).sum(1))
    support = total / (total + 1.0)
    shift = (cy + slope * np.clip(depth - cx, -2 * tol, 2 * tol)).clip(
        -3 * tol, 3 * tol
    )
    return shift * support, support / (1 + (dispersion / tol) ** 2)


def calibrate_depths(registration, *, tolerance, pixel_sigma=3.0, radius_px=None):
    """Return a new registration with local depth scale, offset and confidence.

    Inputs are already registered in world units. Missing tracks are NaN.
    An isolated mask component with no corroborated anchors keeps its prior.
    """
    if (
        not np.isfinite([tolerance, pixel_sigma]).all()
        or min(tolerance, pixel_sigma) <= 0
        or (radius_px is not None and (not np.isfinite(radius_px) or radius_px <= 0))
    ):
        raise ValueError("expected positive scales")
    views = {
        k: _prepare(DepthMap(v.camera, v.depth, v.normals, v.confidence, 1.0))
        for k, v in registration["views"].items()
    }
    if len(views) < 2 or set(views) != set(registration["tracks"]):
        raise ValueError("expected a track array for each camera")
    pts, votes, trust = _verified(registration, views, pixel_sigma)
    result, report, verified = {}, {}, {}
    for k, v in views.items():
        xy, _, _ = votes[k]
        radius = radius_px or max(4 * pixel_sigma, min(v.depth.shape) * 0.105)
        target = pts @ _frame(v.camera)[2]
        observed = _sample(v.depth * v.confidence, xy) / np.maximum(
            _sample(v.confidence, xy), 1e-9
        )
        valid = (trust[k] > 0.02) & (abs(observed - target) < 4 * tolerance)
        verified[k] = np.where(valid[:, None], xy, np.nan)
        comp, _ = label(v.confidence > 0.01)
        group = _sample(comp, xy.round())
        shift = np.zeros_like(v.depth)
        confidence = v.confidence.copy()
        for idx in np.unique(group[valid]):
            keep = valid & (group == idx)
            if not idx or keep.sum() < 3:
                continue
            ids = np.flatnonzero(keep)
            tree = cKDTree(xy[ids])
            pixels = np.argwhere(comp == idx)
            for start in range(0, len(pixels), 16384):
                rows = pixels[start : start + 16384]
                ii = tuple(rows.T)
                dist, j = tree.query(rows[:, ::-1], k=min(len(ids), 16))
                near = ids[j]
                w = trust[k][near] * np.exp(-0.5 * (dist / radius) ** 2)
                shift[ii], certainty = _local_affine(
                    observed[near], target[near], w, v.depth[ii], tolerance
                )
                confidence[ii] *= 0.15 + 0.85 * certainty
        result[k] = DepthMap(v.camera, v.depth + shift, v.normals, confidence, 1.0)
        report[k] = dict(
            anchors=int(valid.sum()),
            corrected=int(np.count_nonzero(shift)),
            peak=float(np.max(abs(shift))),
        )
    return dict(registration, views=result, tracks=verified, calibration=report)


def _patch_samples(view, image, xyz):
    import cv2

    m = view.camera
    q = xyz @ m[:, :3].T + m[:, 3]
    uv = (q[..., :2] / np.maximum(q[..., 2:], 1e-8)).astype("f")
    uv = uv.reshape(len(xyz), -1, 2)
    a = cv2.remap(image, uv, None, cv2.INTER_LINEAR).reshape(xyz.shape[:-1])
    w = cv2.remap(view.confidence, uv, None, cv2.INTER_LINEAR).reshape(a.shape)
    w = np.where(q[..., 2] > 0, w, 0)
    a = a - a.mean(-1, keepdims=True)
    std = np.sqrt((a * a).mean(-1))
    return a / np.maximum(std[..., None], 1e-6), w.min(-1) * np.minimum(1.0, std / 5.0)


def _peak(scores, weights, steps):
    # Exclude peaks at the ends and repeated patterns with a rival peak.
    ids = np.arange(len(scores))
    best = scores.argmax(1)
    b = best.clip(1, len(steps) - 2)
    peak = scores[ids, b]
    left, right = scores[ids, b - 1], scores[ids, b + 1]
    other = np.where(abs(np.arange(len(steps)) - b[:, None]) > 2, scores, -1).max(1)
    offset = (0.5 * (right - left) / np.maximum(2 * peak - left - right, 1e-6)).clip(
        -0.5, 0.5
    )
    conf = (
        (best == b)
        * weights[ids, b]
        * np.clip((peak - 0.58) / 0.32, 0, 1)
        * np.clip((peak - other) / 0.15, 0, 1)
    )
    return steps[b] + offset * (steps[1] - steps[0]), conf


def _consensus(records, views, radius):
    """One confidence budget per camera, then robust agreement in world space."""
    d, w = np.stack([r[2:] for r in records]).transpose(1, 0, 2)
    # Correlated pairs sharing a camera cannot add arbitrary evidence.
    # Each camera's total vote is capped at its strongest usable pair.
    total = {k: np.zeros(d.shape[1]) for k in views}
    peak = {k: np.zeros(d.shape[1]) for k in views}
    for (a, b, _, _), weight in zip(records, w):
        for k in (a, b):
            total[k] += weight
            np.maximum(peak[k], weight, out=peak[k])
    budget = {k: peak[k] / np.maximum(total[k], 1e-12) for k in views}
    for (a, b, _, _), weight in zip(records, w):
        weight *= np.minimum(budget[a], budget[b])

    order = np.argsort(d, axis=0)
    sorted_w = np.take_along_axis(w, order, axis=0)
    mass = sorted_w.sum(0)
    mid = np.argmax(sorted_w.cumsum(0) >= 0.5 * mass, axis=0)
    col = np.arange(len(mid))
    center = d[order[mid, col], col]
    # A split vote without a clear majority is an abstention, not a halfway surface.
    for _ in range(2):
        kernel = np.maximum(0.0, 1.0 - ((d - center) / radius) ** 2) ** 2
        votes = kernel * w
        amount = votes.sum(0)
        center = (votes * d).sum(0) / np.maximum(amount, 1e-12)
    agreement = np.clip(2 * amount / np.maximum(mass, 1e-12) - 1, 0, 1)
    strength = np.minimum(amount, 1.0) * agreement
    support = {k: np.zeros(len(mid), bool) for k in views}
    for (a, b, _, _), weight in zip(records, votes):
        for k in (a, b):
            support[k] |= (weight > 0.015) & (strength > 0.05)
    return np.where(strength > 0, center, 0.0), strength, support


def patch_stereo(
    vertices, axis, views, images, visibility, *, limit, samples=33, consensus=False
):
    """Robust local tangent-plane sweep. Output is displacement on the specified axis.

    The support counts distinct cameras in accepted pairs. Only use calibrated
    images in exactly the same crop and resolution as the corresponding maps.
    """
    import cv2

    if (
        set(images) != set(views)
        or len(views) < 2
        or not np.isfinite(limit)
        or limit <= 0
        or not isinstance(samples, int)
        or not 7 <= samples <= 129
    ):
        raise ValueError("invalid stereo images or range")
    steps = np.linspace(-limit, limit, samples)
    gray = {}
    rays = {}
    pitch = {}
    for k, v in views.items():
        im = np.asarray(images[k])
        if im.shape != v.depth.shape or im.dtype != np.uint8:
            raise ValueError("expected registered grayscale bytes")
        gray[k] = cv2.GaussianBlur(im.astype("f"), (3, 3), 0.7)
        uv, jac = project_camera(vertices, v.camera)
        rays[k] = _normalize(_rays(v.camera, uv)[1])
        pitch[k] = 1 / np.maximum(np.linalg.norm(jac, axis=2).mean(1), 1e-9)
    tangent = _normalize(np.cross(axis, np.eye(3)[np.argmin(abs(axis), 1)]))
    side = np.cross(axis, tangent)
    patch = np.indices((5, 5)).reshape(2, -1).T - 2
    records = []
    for a, b in combinations(views, 2):
        angle = np.linalg.norm(np.cross(rays[a], rays[b]), axis=1)
        eligible = visibility[a] & visibility[b] & (angle > 0.14)
        for k in (a, b):
            eligible &= (rays[k] * axis).sum(1) < -0.38
        selected = np.flatnonzero(eligible)
        offset, confidence = np.zeros((2, len(vertices)))
        for start in range(0, len(selected), 192):
            i = selected[start : start + 192]
            width = 1.9 * np.sqrt(pitch[a][i] * pitch[b][i])
            local = (
                tangent[i, None, :] * patch[None, :, 0, None]
                + side[i, None, :] * patch[None, :, 1, None]
            )
            xyz = (
                vertices[i, None, None, :]
                + axis[i, None, None, :] * steps[None, :, None, None]
                + local[:, None, :, :] * width[:, None, None, None]
            )
            u, wu = _patch_samples(views[a], gray[a], xyz)
            v, wv = _patch_samples(views[b], gray[b], xyz)
            weights = np.sqrt(wu * wv)
            corr = np.where(weights > 0.015, (u * v).mean(-1), -1.0)
            offset[i], confidence[i] = _peak(corr, weights, steps)
        if consensus:
            # A given subpixel mismatch has more depth leverage at small baselines.
            confidence *= np.clip((angle / 0.5) ** 2, 0.0, 1.0)
        records.append((a, b, offset, confidence))
    if consensus:
        pitch_median = np.median(np.stack(list(pitch.values())), axis=0)
        radius = np.maximum(2.5 * (steps[1] - steps[0]), 2.0 * pitch_median)
        return _consensus(records, views, radius)
    d, w = np.stack([r[2:] for r in records]).transpose(1, 0, 2)
    best = np.take_along_axis(d, w.argmax(0)[None, :], axis=0)
    w = w / (1 + ((d - best) / (2 * (steps[1] - steps[0]))) ** 2)
    strength = w.sum(0)
    support = {k: np.zeros(len(vertices), bool) for k in views}
    for (a, b, _, _), weight in zip(records, w):
        for k in (a, b):
            support[k] |= weight > 0.05
    return (w * d).sum(0) / np.maximum(strength, 1e-10), strength.clip(0, 1), support
