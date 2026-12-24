"""Calibrated observations, open target reconstruction and optional carrier fitting."""

import numpy as np
from .asset_adaptive import grow as grow
from .asset_finish import (
    finish as finish,
    select_finish as select_finish,
    remesh as remesh,
)
from .surface_edit import DepthMap, GraphLevel, reconstruct_target, transfer_topology
from .surface_edit.reconstruction import _frame, _normalize, _prepare


def finish_parts(parts, views, labels, **settings):
    """Fit independent meshes using registered part IDs. Exclude mixed border normals."""
    from dataclasses import replace
    from scipy.ndimage import binary_erosion

    if not parts or not views or labels.keys() != views.keys():
        raise ValueError("need parts and one label map per view")
    results = {}
    for key, (p, f) in parts.items():
        isolated = {}
        for camera, view in views.items():
            ids = np.asarray(labels[camera])
            if ids.shape != view.depth.shape:
                raise ValueError("label map dimensions differ from depth")
            confidence = binary_erosion(ids == key) * np.asarray(view.confidence)
            if np.count_nonzero(confidence) >= 16:
                isolated[camera] = replace(view, confidence=confidence)
        if isolated:
            results[key] = finish(p, f, isolated, **settings)
        else:
            results[key] = dict(positions=np.copy(p), faces=np.copy(f))
        results[key]["observed"] = list(isolated)
    return results


def observe_depth(K, world_to_camera, depth, *, mask=1.0, jump=0.04):
    """Metric positive camera Z. Return the world-axis depth expected by the shared solver."""
    K = np.asarray(K, float)
    T = np.asarray(world_to_camera, float)
    z = np.asarray(depth, float)
    if (
        K.shape != (3, 3)
        or T.shape != (4, 4)
        or z.ndim != 2
        or min(z.shape) < 3
        or not np.isfinite(K).all()
        or not np.isfinite(T).all()
        or not np.allclose(K[2], [0, 0, 1])
        or not np.allclose(T[3], [0, 0, 0, 1])
        or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5)
        or np.linalg.det(T[:3, :3]) < 0
        or min(K[0, 0], K[1, 1], jump) <= 0
    ):
        raise ValueError("expected pinhole K and rigid world-to-camera matrix")
    w = np.broadcast_to(np.asarray(mask, float), z.shape).copy()
    if not np.isfinite(w).all() or w.min() < 0 or w.max() > 1:
        raise ValueError("invalid support")
    ok = np.isfinite(z) & (z > 0) & (w > 0)
    z = np.where(ok, z, 0)
    y, x = np.indices(z.shape)
    p = (np.stack((x, y, np.ones_like(x)), 2) @ np.linalg.inv(K).T) * z[..., None]
    dy, dx = np.gradient(p, axis=(0, 1))
    m = K @ T[:3]
    n = _normalize(np.cross(dy, dx)) @ T[:3, :3] @ _frame(m).T
    valid = ok.copy()
    for axis in (0, 1):
        for s in (-1, 1):
            valid &= np.roll(ok, s, axis) & (abs(np.roll(z, s, axis) - z) < jump)
    valid[[0, -1]] = False
    valid[:, [0, -1]] = False
    return DepthMap(m, z - T[2, 3], n, w * valid, 1.0)


def stereo(left, right, K0, K1, baseline, *, disparities, masks=(1.0, 1.0), jump=0.04):
    """Rectified uint8 grayscale pair. Centers (0,0,0),(baseline,0,0)."""
    import cv2 as cv

    a, b = np.asarray(K0, float), np.asarray(K1, float)
    if (
        left.shape != right.shape
        or left.ndim != 2
        or left.dtype != np.uint8
        or right.dtype != np.uint8
        or baseline <= 0
        or disparities <= 0
        or not np.allclose((a - b).ravel()[[0, 1, 3, 4, 5, 6, 7, 8]], 0)
    ):
        raise ValueError("need matched rectified cameras and grayscale pair")
    num = 16 * int(np.ceil(disparities / 16))

    def match(x, y, minimum):
        return (
            cv.StereoSGBM_create(
                minDisparity=minimum,
                numDisparities=num,
                blockSize=5,
                P1=200,
                P2=800,
                disp12MaxDiff=1,
                uniquenessRatio=8,
                speckleWindowSize=80,
                speckleRange=2,
                mode=cv.STEREO_SGBM_MODE_SGBM_3WAY,
            ).compute(x, y)
            / 16.0
        )

    d0 = match(left, right, 0)
    d1 = -match(right, left, 1 - num)
    y, x = np.indices(left.shape)
    views = {}
    for i, (d, other, k) in enumerate([(d0, d1, a), (d1, d0, b)]):
        u = np.rint(x + (2 * i - 1) * d).astype(int)
        err = abs(other[y, u.clip(0, x.shape[1] - 1)] - d)
        den = d + b[0, 2] - a[0, 2]
        ok = (
            (d >= 0) & (d < num) & (err < 1.5) & (u >= 0) & (u < x.shape[1]) & (den > 0)
        )
        z = np.divide(a[0, 0] * baseline, den, out=np.zeros_like(d), where=ok)
        T = np.eye(4)
        T[0, 3] = -i * baseline
        views[i] = observe_depth(
            k, T, z, mask=np.asarray(masks[i]) * np.exp(-(err**2) / 2) * ok, jump=jump
        )
    return views


def fuse(views, *, voxel, stride=2, truncation=None, screen=None, **options):
    """Already metric observations. For relative maps use register_depths first."""
    if len(views) < 2:
        raise ValueError("need multiple observations")
    centers = []
    for v in views.values():
        _prepare(v)
        c = np.linalg.solve(v.camera[:, :3], -v.camera[:, 3])
        if any(np.allclose(c, q, atol=1e-8, rtol=0) for q in centers):
            raise ValueError("repeated camera")
        centers.append(c)
    reg = dict(
        views=views,
        tracks={k: np.empty((0, 2)) for k in views},
        points=np.empty((0, 3)),
    )
    return reconstruct_target(
        reg,
        voxel=voxel,
        stride=stride,
        truncation=4 * voxel if truncation is None else truncation,
        screen=voxel if screen is None else screen,
        **options,
    )


def reconstruct(views, images, *, voxel, fusion=None, **options):
    """Build the initial topology from registered depth, then adapt it."""
    seed = fuse(views, voxel=voxel, **(fusion or {}))
    return grow(seed.vertices, seed.faces, views, images, **options)


def fit(
    vertices,
    faces,
    target,
    *,
    radius,
    limit,
    regions=None,
    levels=None,
    validation=None,
    views=None,
    images=None,
    feedback=None,
    **options,
):
    """Generic named soft regions and optional explicit pins, in carrier space."""
    if regions is None:
        regions = {"surface": np.ones(len(vertices))}
    if levels is None:
        levels = [GraphLevel(2 * radius, 0.25, 0.03), GraphLevel(radius, 0.14, 0.03)]
    if feedback is not None and images is None:
        raise ValueError("feedback requires images and views")
    if images is not None:
        unsupported = set(options) - {"pins", "min_views", "min_cos"}
        if unsupported:
            raise ValueError(
                f"geometry-only options in image refinement: {sorted(unsupported)}"
            )
    result = transfer_topology(
        vertices,
        faces,
        target,
        levels,
        regions=regions,
        radius=radius,
        limit=limit,
        **options,
    )
    if images is not None or views is not None:
        from .asset_feedback import refine, pixel_gate

        if not views or not images:
            raise ValueError("pass both views and images")
        result["geometry_report"] = result["report"]
        q, log = refine(
            vertices,
            faces,
            result["positions"],
            views,
            images,
            regions=regions,
            pins=options.get("pins", ()),
            limit=limit,
            **(feedback or {}),
        )
        result["positions"] = q
        result["feedback"] = log
        move = np.linalg.norm(q - vertices, axis=1)
        result["report"] = dict(
            status="refined" if move.max() > 0 else "unchanged",
            changed=int((move > 0).sum()),
            max_step=float(move.max()),
        )
    if validation is not None:
        decision = (
            pixel_gate(vertices, result["positions"], faces, validation, radius)
            if images is not None
            else validate(vertices, result["positions"], validation, tolerance=radius)
        )
        result["validation"] = decision
        if decision["winner"] == "base":
            result["candidate"] = result["positions"]
            result["positions"] = np.array(vertices, copy=True)
            result["report"] = dict(
                result["report"], status="validation_rejected", changed=0, max_step=0.0
            )
    return result


def validate(base, candidate, views, *, tolerance):
    """Score corresponding vertices against withheld metric Z. Penalize lost visibility."""
    from .surface_edit.render_gate import choose_render
    from .surface_edit.projection import project_camera
    from .surface_edit.reconstruction import _sample

    if tolerance <= 0 or not views or np.shape(base) != np.shape(candidate):
        raise ValueError("need paired positions and validation views")
    scores = {"base": {}, "candidate": {}}
    counts = {}
    for k, v in views.items():
        v = _prepare(v)

        def residual(p):
            uv = project_camera(p, v.camera)[0]
            w = _sample(v.confidence, uv)
            depth = _sample(v.depth * v.confidence, uv) / np.maximum(w, 1e-12)
            return np.abs(depth - p @ _frame(v.camera)[2]), w

        a, wa = residual(base)
        b, wb = residual(candidate)
        keep = (wa > 0.5) & (a < tolerance)
        counts[k] = int(keep.sum())
        if counts[k] < 12:
            raise ValueError("too few common observations")
        for name, err in [("base", a), ("candidate", np.where(wb > 0.5, b, tolerance))]:
            med, tail = np.percentile(err[keep], [50, 90])
            scores[name][k] = dict(
                median=float(med), p90=float(tail), mean=float(err[keep].mean())
            )
    winner, report = choose_render(scores)
    return dict(winner=winner, counts=counts, scores=scores, report=report)


def carrier(view, *, stride=12, jump=0.05):
    """Triangulate observed pixels without connecting depth discontinuities."""
    from .surface_edit.reconstruction import _rays

    if stride < 1 or jump <= 0:
        raise ValueError("invalid grid")
    z = view.depth[::stride, ::stride]
    y, x = np.indices(z.shape)
    uv = np.c_[x.ravel(), y.ravel()] * stride
    origin, ray = _rays(view.camera, uv)
    p = origin + ray * z.reshape(-1, 1)
    i = np.arange(z.size).reshape(z.shape)[:-1, :-1].ravel()
    n = z.shape[1]
    f = np.vstack([np.c_[i, i + n, i + 1], np.c_[i + 1, i + n, i + n + 1]])
    w = view.confidence[::stride, ::stride].ravel()
    f = f[(w[f].min(1) > 0.01) & (np.ptp(z.ravel()[f], axis=1) < jump)]
    if not len(f):
        raise ValueError("no connected samples")
    ids, rev = np.unique(f, return_inverse=True)
    return p[ids], rev.reshape(-1, 3)
