"""Local shape priors from registered relative depth and camera-space normals."""

from dataclasses import dataclass
from itertools import combinations
import numpy as np
from scipy import sparse

from .observations import Hits, geometry_signature, topology, _unit
from .differential import differential, sample_grid_field
from .projection import project_camera
from .graph import _block
from .graph_fit import fit_graph, view_system, _check_rms
from .surface_arap import _indices
from .quality import inspect_surface


@dataclass
class GeometryView:
    hits: Hits
    depth: np.ndarray
    normals: np.ndarray
    confidence: object = 1.0
    relative: bool = True
    calibration: object = True


def moge_geometry(session, rgb, *, tokens=1600, mirror=False):
    """Run a dynamic MoGe-2 normal export. No metric scale or camera recovery."""
    a = np.asarray(rgb)
    if (
        a.ndim != 3
        or a.shape[-1] != 3
        or a.dtype != np.uint8
        or not isinstance(tokens, int)
        or tokens < 1
    ):
        raise ValueError("expected RGB bytes and a positive token count")
    pts, n, mask = session.run(
        ["points", "normal", "mask"],
        {
            "image": np.ascontiguousarray(a.transpose(2, 0, 1)[None], dtype="f")
            / 255.0,
            "num_tokens": np.array(tokens, dtype=np.int64),
        },
    )
    if (
        pts.shape != (1, *a.shape)
        or n.shape != pts.shape
        or mask.shape != (1, *a.shape[:2])
    ):
        raise ValueError("unexpected geometry output grid")
    confidence = mask[0].clip(0, 1)
    if mirror:
        reverse = moge_geometry(session, a[:, ::-1], tokens=tokens)
        # A reflected image inverts the X coordinate of the predicted normal.
        other = reverse["normals"][:, ::-1] * [-1.0, 1.0, 1.0]
        cosine = (other * n[0]).sum(2)
        confidence = np.minimum(confidence, reverse["confidence"][:, ::-1]) * np.clip(
            (cosine - 0.8) / 0.2, 0, 1
        )
    return dict(depth=pts[0, :, :, 2].copy(), normals=n[0], confidence=confidence)


def _normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _frame(cam):
    # Projection convention is right, down, away. Ortho has no depth row.
    axis = cam[2, :3]
    if np.linalg.norm(axis) < 1e-10:
        axis = np.cross(cam[0, :3], cam[1, :3])
    z = _normalize(axis)
    x = _normalize(cam[0, :3] - (cam[0, :3] @ z) * z)
    y = np.cross(z, x)
    if y @ cam[1, :3] <= 0:
        raise ValueError("expected a right-handed camera frame")
    return np.stack((x, y, z))


def _align(x, y, w):
    """Robust positive scale and shift on trusted, spatially balanced samples."""
    if (w > 0).sum() < 12 or not np.ptp(x[w > 0]) > 1e-10:
        return None
    m = np.column_stack((x, np.ones(len(x))))
    weight = w
    for _ in range(5):
        a, b = np.linalg.lstsq(
            m * np.sqrt(weight[:, None]), y * np.sqrt(weight), rcond=None
        )[0]
        residual = abs(a * x + b - y)
        scale = max(1e-10, np.median(residual[w > 0]) * 1.4826)
        weight = w / np.hypot(1, residual / (2 * scale))
    denom = np.sum(weight * (y - np.average(y, weights=weight)) ** 2)
    if a <= 0 or denom < 1e-14 or np.sum(weight * residual**2) > 0.8 * denom:
        return None
    return float(a), float(b)


def _sample_view(p, view, topo, sig):
    h = view.hits
    if h.topology != topo or h.geometry != sig or h.uv is None or h.ids.shape[1] != 1:
        raise ValueError("expected current observe_vertices hits")
    idx = h.ids[:, 0]
    uv, j = project_camera(p[idx], h.camera)
    if not np.allclose(uv, h.uv, rtol=0, atol=1e-4):
        raise ValueError("stale camera")
    z, n = np.asarray(view.depth, float), np.asarray(view.normals, float)
    if z.shape != h.shape or n.shape != h.shape + (3,):
        raise ValueError("expected registered depth and HWC normals")
    valid = (
        np.isfinite(z) & np.isfinite(n).all(-1) & (np.linalg.norm(n, axis=-1) > 1e-6)
    )
    conf = _unit(view.confidence, h.shape)
    raw = np.dstack((z, n, conf, valid.astype(float), _unit(view.calibration, h.shape)))
    sample = sample_grid_field(np.where(valid[:, :, None], raw, 0), uv, order=1)
    d = sample[:, 0]
    w = sample[:, 4] * (sample[:, 5] > 0.999999)
    frame = _frame(h.camera)
    normal = _normalize(sample[:, 1:4]) @ frame
    rays = _normalize(np.cross(j[:, 0], j[:, 1]))
    incidence = -(normal * rays).sum(1)
    w *= np.clip((incidence - 0.2) / 0.5, 0, 1)
    axis = frame[2]
    current = p[idx] @ axis
    weight = np.zeros(len(p))
    delta = np.zeros(len(p))
    normals = np.zeros_like(p)
    directions = np.zeros_like(p)
    if view.relative:
        key = h.xy[:, 1] * h.shape[1] + h.xy[:, 0]
        counts = np.bincount(key)
        fit = _align(d, current, w * sample[:, 6] / counts[key])
    else:
        fit = (1.0, 0.0)
    if fit is not None:
        # Intersect the fixed source ray with the predicted depth plane.
        # Retain the signed distance to its local tangent, not a pixel landmark.
        step = (fit[0] * d + fit[1] - current) / np.maximum(rays @ axis, 1e-8)
        delta[idx] = -step * incidence
        weight[idx] = w
        normals[idx] = normal
        directions[idx] = rays
    return delta, normals, weight, directions, fit


@dataclass
class Relief:
    topology: str
    geometry: bytes
    offset: np.ndarray
    normal: np.ndarray
    weight: np.ndarray
    report: dict
    cameras: tuple
    gates: dict | None = None
    raw_offset: np.ndarray | None = None


def estimate_relief(
    vertices,
    faces,
    views,
    *,
    tolerance,
    max_offset,
    min_angle=8.0,
    normal_angle=30.0,
    soft_offset=False,
    diagnostic_masks=False,
):
    """Fuse agreeing pairs in mesh units. Repeated cameras never add evidence.

    soft_offset attenuates coherent large residuals and caps the proposed
    target. Use with independent image observations, not as absolute depth.
    """
    p = np.asarray(vertices, float)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not np.isfinite(p).all()
        or not np.isfinite([tolerance, max_offset, min_angle, normal_angle]).all()
        or min(tolerance, max_offset) <= 0
        or not 0 < min_angle < 90
        or not 0 < normal_angle < 90
    ):
        raise ValueError("invalid surface or prior thresholds")
    topo, sig = topology(len(p), faces), geometry_signature(p)
    data = {k: _sample_view(p, v, topo, sig) for k, v in views.items()}
    weights = np.zeros(len(p))
    normal = np.zeros_like(p)
    offset = np.zeros(len(p))
    pairs = []
    stages = np.zeros(len(p), dtype=np.uint8)
    cos = np.cos(np.deg2rad(normal_angle))
    for a, b in combinations(data, 2):
        u, x, w, r, _ = data[a]
        v, y, q, s, _ = data[b]
        dot = np.abs((r * s).sum(1))
        seen = (w > 0) & (q > 0) & (dot < np.cos(np.deg2rad(min_angle)))
        agree = (x * y).sum(1)
        # Compare absolute offsets, not just the directions of the normals.
        gap = abs(u - v)
        aligned = seen & (agree > cos)
        coherent = aligned & (gap < tolerance)
        magnitude = np.maximum(abs(u), abs(v))
        inside = coherent & (magnitude <= max_offset)
        keep = coherent if soft_offset else inside
        if diagnostic_masks:
            for rank, passed in enumerate((seen, aligned, coherent, inside), 1):
                stages[passed] = np.maximum(stages[passed], rank)
        pairs.append(
            dict(
                views=[a, b],
                eligible=int(seen.sum()),
                agreed=int(keep.sum()),
                aligned=int(aligned.sum()),
                coherent=int(coherent.sum()),
                over_limit=int((coherent & ~inside).sum()),
            )
        )
        score = (
            np.sqrt(w * q)
            * np.clip((agree - cos) / (1 - cos), 0, 1)
            * np.clip(1 - (gap / tolerance) ** 2, 0, 1)
        )
        score *= np.minimum(1, np.sqrt(np.maximum(0, 1 - dot**2)) / 0.5)
        if soft_offset:
            score *= (max_offset / np.maximum(magnitude, max_offset)) ** 2
        use = keep & (score > weights)
        weights[use] = score[use]
        normal[use] = _normalize((x * w[:, None] + y * q[:, None])[use])
        offset[use] = (u[use] * w[use] + v[use] * q[use]) / (w[use] + q[use])
    raw_offset = offset.copy() if soft_offset else None
    if soft_offset:
        np.clip(offset, -max_offset, max_offset, out=offset)
    return Relief(
        topo,
        sig,
        offset,
        normal,
        weights,
        dict(
            calibration={k: v[-1] for k, v in data.items()},
            pairs=pairs,
            supported=int((weights > 0).sum()),
        ),
        tuple(view.hits.camera.copy() for view in views.values()),
        dict(
            no_pair=stages == 0,
            normal=stages == 1,
            disagreement=stages == 2,
            over_limit=stages == 3,
        )
        if diagnostic_masks
        else None,
        raw_offset,
    )


def audit_relief(vertices, result, faces, view, *, regions):
    """Evaluate a held-out view at fixed source correspondences and calibration.

    Report area-weighted point-to-plane error. No new visibility is inferred.
    """
    p, q = np.asarray(vertices, float), np.asarray(result, float)
    f = np.asarray(faces)
    if p.shape != q.shape or not np.isfinite(q).all():
        raise ValueError("expected same-topology positions")
    delta, normal, w, _, fit = _sample_view(
        p, view, topology(len(p), f), geometry_signature(p)
    )
    a, b, c = p[f].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    mass = np.bincount(f.ravel(), np.repeat(area, 3), minlength=len(p))
    residual = delta - ((q - p) * normal).sum(1)
    rows = {}
    for key, mask in regions.items():
        weights = w * _unit(mask, (len(p),)) * mass
        valid = weights > 0
        xy = view.hits.xy[valid[view.hits.ids[:, 0]]]
        row = dict(samples=int(valid.sum()), pixels=len(np.unique(xy, axis=0)))
        if valid.any():
            row.update(
                before=float(np.sqrt(np.average(delta**2, weights=weights))),
                after=float(np.sqrt(np.average(residual**2, weights=weights))),
            )
        rows[key] = row
    return dict(calibration=fit, regions=rows)


def fit_relief(
    vertices,
    faces,
    relief,
    levels,
    *,
    regions,
    limit,
    matches=(),
    pins=(),
    normal_length=None,
    region_weight=0.5,
    anchor_tolerance_px=0.25,
    guard=None,
    holdout=None,
    min_pixels=12,
    holdout_tolerance=0.0,
):
    """One fixed-visibility step on supported regions. Preserve explicit image matches."""
    p = np.asarray(vertices, float)
    f = np.asarray(faces)
    if (
        topology(len(p), f) != relief.topology
        or geometry_signature(p) != relief.geometry
    ):
        raise ValueError("stale surface priors")
    normal_length = limit if normal_length is None else normal_length
    if (
        not regions
        or not np.isfinite(
            [limit, normal_length, region_weight, anchor_tolerance_px]
        ).all()
        or limit <= 0
        or min(normal_length, region_weight, anchor_tolerance_px) < 0
    ):
        raise ValueError("invalid relief controls")
    if (
        not isinstance(min_pixels, int)
        or min_pixels < 1
        or not np.isfinite(holdout_tolerance)
        or holdout_tolerance < 0
    ):
        raise ValueError("invalid holdout settings")
    matches = tuple(matches)
    if holdout is not None:
        cameras = relief.cameras + tuple(m.hits.camera for m in matches)

        # Two crops, zoom levels or sensor rolls about the same camera
        # center cannot supply independent validation.
        def center(m):
            return np.linalg.svd(m)[2][-1]

        if any(
            abs(center(m) @ center(holdout.hits.camera)) > 1 - 1e-10 for m in cameras
        ):
            raise ValueError("reserve a distinct camera for validation")
    masks = {k: _unit(v, (len(p),)) for k, v in regions.items()}
    mobility = np.maximum.reduce(list(masks.values()))
    mobility[_indices(pins, len(p), "pin")] = 0
    weight = _unit(relief.weight, (len(p),))
    active = (mobility > 0) & (weight > 0)
    report = dict(supported=int(active.sum()))

    def stop(reason):
        return dict(positions=p.copy(), report=dict(report, status=reason), history=[])

    if not active.any():
        return stop("no_consensus")
    use = f[active[f].any(1)]
    subset, rev = np.unique(use, return_inverse=True)
    tri = rev.reshape(-1, 3)
    q = p[subset]
    ids = np.flatnonzero(active[subset])
    glob = subset[ids]
    a, b, c = q[tri].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    mass = np.bincount(tri.ravel(), np.repeat(area, 3))[ids]
    mass /= np.maximum(mass.mean(), 1e-12)
    w = mass * weight[glob] * mobility[glob]
    n = relief.normal[glob]
    target = relief.offset[glob]
    # Per-vertex point-to-plane rows plus area-weighted regional means.
    scale = np.sqrt(w)
    B = _block(ids[:, None], n[:, None, None, :], len(q))
    pooled = []
    for key, mask in masks.items():
        m = mask[glob] * w
        if m.sum() > 0:
            pooled.append(m / np.sqrt(m.sum()) * np.sqrt(region_weight))
    rows = sparse.vstack(
        [sparse.diags(scale), sparse.csr_matrix(np.stack(pooled))], format="csr"
    )
    A = rows @ B
    rhs = rows @ target
    internal = tri[active[subset][tri].all(1)]
    if normal_length and len(internal):
        goal = _normalize(relief.normal[subset[internal]].mean(1))
        rest = differential(q[internal], "normals")[0]
        goal[(rest * goal).sum(1) < 0] *= -1
        face_area = np.linalg.norm(
            np.cross(
                q[internal[:, 1]] - q[internal[:, 0]],
                q[internal[:, 2]] - q[internal[:, 0]],
            ),
            axis=1,
        )
        nw = normal_length * np.sqrt(
            weight[subset[internal]].min(1) * face_area / face_area.mean()
        )
    else:
        internal = []
    anchor = []
    anchor_scales = []
    lookup = np.full(len(p), -1, int)
    lookup[subset] = np.arange(len(q))
    for item in matches:
        if (
            item.hits.geometry != relief.geometry
            or item.hits.topology != relief.topology
        ):
            raise ValueError("stale anchor")
        camera, ix, bary, xy, confidence = item.correspondences()
        keep = active[ix].any(1)
        if keep.any():
            _, jac = project_camera(p[ix[keep, 0]], camera)
            anchor_scales.append(
                1.0 / np.maximum(np.median(np.linalg.norm(jac, axis=2)), 1e-10)
            )
            anchor.append(
                (camera, lookup[ix[keep]], bary[keep], xy[keep], confidence[keep])
            )

    def system(x, index):
        matrices = [A]
        errors = [rhs - A @ (x - q).ravel()]
        if len(internal):
            normals, jac = differential(x[internal], "normals")
            matrices.append(
                _block(
                    internal, np.stack(jac, axis=1) * nw[:, None, None, None], len(q)
                )
            )
            errors.append(((goal - normals) * nw[:, None]).ravel())
        for obs, factor in zip(anchor, anchor_scales):
            j, y = view_system(x, tri, [obs])
            matrices.append(j * factor)
            errors.append(y * factor)
        return sparse.vstack(matrices, format="csr"), np.concatenate(errors)

    def errors(x):
        residual = B @ (x - q).ravel() - target
        return dict(
            plane_rms=float(np.sqrt(np.average(residual**2, weights=w))),
            regional={
                k: float(np.average(residual, weights=w * m[glob]))
                for k, m in masks.items()
                if np.any(w * m[glob])
            },
            normal_deg=float(
                np.degrees(
                    np.arccos(
                        np.clip(
                            (differential(x[internal], "normals")[0] * goal).sum(1),
                            -1,
                            1,
                        )
                    )
                ).mean()
            )
            if len(internal)
            else None,
        )

    strength = np.where(active[subset], mobility[subset] * np.sqrt(weight[subset]), 0.0)
    settings = dict(min_normal_dot=0.8, repair_steps=3)
    settings.update(guard or {})
    result = fit_graph(
        q,
        tri,
        system,
        levels,
        mobility=strength,
        guard=settings,
        refinement=lambda x, i, lvl, g: np.ones(len(x)),
        checks=[(a, anchor_tolerance_px) for a in anchor],
    )
    dx = result["positions"] - q
    # Keep a single update local to the original observation grid.
    longest = float(np.linalg.norm(dx, axis=1).max())
    trial = q + dx * min(1.0, limit / max(longest, 1e-15))
    report.update(before=errors(q), trial=errors(trial))
    if anchor:
        checks = [(obs, anchor_tolerance_px) for obs in anchor]
        old, new = _check_rms(q, checks), _check_rms(trial, checks)
        report.update(anchors_before_px=old.tolist(), anchors_trial_px=new.tolist())
        if np.any(new > old + anchor_tolerance_px):
            return stop("anchor_rejected")
    if not inspect_surface(
        q, trial, tri, strict=False, min_normal_dot=settings["min_normal_dot"] - 1e-9
    )["within_bounds"]:
        return stop("guard_rejected")
    if report["trial"]["plane_rms"] >= report["before"]["plane_rms"]:
        return stop("no_improvement")
    out = p.copy()
    out[subset] = trial
    if holdout is not None:
        changed = np.any(out != p, axis=1)
        test = audit_relief(
            p,
            out,
            f,
            holdout,
            regions={
                key: m * changed for key, m in masks.items() if np.any(m[changed])
            },
        )
        report["holdout"] = test
        rejected = False
        for row in test["regions"].values():
            if row["pixels"] < min_pixels:
                row["status"] = "insufficient_support"
            elif row["after"] > row["before"] + holdout_tolerance:
                row["status"] = "regressed"
            else:
                row["status"] = "passed"
            rejected |= row["status"] != "passed"
        if rejected:
            return stop("holdout_rejected")
    report.update(
        status="accepted",
        changed=int(np.any(out != p, axis=1).sum()),
        max_step=float(np.linalg.norm(trial - q, axis=1).max()),
    )
    return dict(positions=out, report=report, history=result["history"])
