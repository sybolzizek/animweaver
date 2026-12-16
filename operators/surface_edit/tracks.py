"""Local automatic reference tracks, indexed by the visible source mesh."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .dense import fuse_vertices, track_vertices
from .descriptors import FeatureGrid, feature_anchors, sample_anchors
from .multiview import split_light
from .observations import Hits, geometry_signature, topology, _unit
from .projection import project_camera


@dataclass
class TrackView:
    hits: Hits
    source: np.ndarray
    target: np.ndarray
    target_region: object = 1.0
    source_region: object = 1.0
    features: tuple[FeatureGrid, FeatureGrid] | None = None


@dataclass
class VertexTracks:
    hits: Hits
    target: np.ndarray
    confidence: np.ndarray

    def table(self):
        """Accepted rows: vertex index, rendered xy, reference xy, score."""
        _, ids, _, target, w = self.correspondences()
        return np.column_stack((ids, self.hits.uv[self.confidence > 0], target, w))

    def correspondences(self):
        ids = self.hits.ids
        w = _unit(self.confidence, (len(ids),))
        t = np.asarray(self.target, float)
        if (
            ids.shape[1] != 1
            or t.shape != (len(ids), 2)
            or not np.isfinite(t[w > 0]).all()
        ):
            raise ValueError("invalid vertex tracks")
        use = w > 0
        return self.hits.camera, ids[use], self.hits.bary[use], t[use], w[use]


def _sample(image, uv):
    from scipy.ndimage import map_coordinates

    return map_coordinates(image, uv.T[::-1], order=1, mode="constant", cval=0.0)


def _features(image, shape):
    g = np.asarray(image)
    if g.dtype != np.uint8 or g.shape != shape:
        raise ValueError("expected registered grayscale bytes")
    high, _ = split_light(g)
    return np.clip(128 + 110 * high, 0, 255).astype("uint8")


def _agreement(a, b, x, y):
    """Evaluate named reference membership at the actual matched coordinates."""
    if not a["regions"] or not b["regions"]:
        return 1.0
    names = sorted(a["regions"].keys() | b["regions"].keys())

    def values(view, xy):
        out = np.zeros((len(xy), len(names)))
        for j, name in enumerate(names):
            if name in view["regions"]:
                mask = np.asarray(view["regions"][name], dtype="f")
                uv = (xy + 0.5) * np.array(mask.shape[::-1]) / np.array(
                    view["ref"].shape[::-1]
                ) - 0.5
                out[:, j] = _sample(mask, uv)
        return out

    u, v = values(a, x), values(b, y)
    ratio = np.minimum(u, v).sum(1) / np.maximum(np.maximum(u, v).sum(1), 1e-6)
    return np.where(ratio >= 0.35, ratio, 0.0)


def _prepare(p, view, radius, travel, cycle, selected):
    import cv2

    h = view.hits
    if h.uv is None or h.ids.shape[1] != 1:
        raise ValueError("use observe_vertices for shared subpixel tracks")
    source = _features(view.source, h.shape)
    ref = _features(view.target, h.shape)
    mask = _unit(view.target_region, h.shape)
    allowed = _unit(view.source_region, h.shape)
    idx = h.ids[:, 0]
    uv, j = project_camera(p, h.camera)
    if not np.allclose(uv[idx], h.uv, atol=1e-4, rtol=0):
        raise ValueError("stale camera")
    seen = np.zeros(len(p))
    # The center alone can be clean while most of the template is hair/background.
    support = cv2.blur(allowed, (2 * radius + 1,) * 2)
    seen[idx] = (
        _sample(allowed, h.uv) * selected[idx] * (_sample(support, h.uv) >= 0.55)
    )
    ids = np.flatnonzero(seen > 0)
    offset = np.zeros_like(uv)
    weight = np.zeros(len(p))
    if len(ids):
        _, d, w = track_vertices(
            p[ids],
            h.camera,
            source,
            ref,
            np.ones(len(ids), bool),
            radius=radius,
            cycle=cycle,
            travel=travel,
        )
        offset[ids] = d
        weight[ids] = w * _sample(mask, uv[ids] + d) * seen[ids]
    learned = np.zeros(len(p), bool)
    if view.features is not None:
        flow, score = feature_anchors(*view.features, h.shape, travel)
        shift, strength = sample_anchors(flow, score, uv[ids], h.shape)
        # Keep successful fine-scale texture registration. A dense feature
        # supplies an anchor only; the peer must still independently match it.
        strength *= seen[ids] * _sample(mask, uv[ids] + shift)
        use = (weight[ids] <= 0.05) & (strength > 0.05)
        learned[ids[use]] = True
        offset[ids[use]] = shift[use]
        weight[ids[use]] = strength[use]
    rays = np.cross(j[:, 0], j[:, 1])
    rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
    return dict(
        cam=h.camera,
        ref=ref,
        mask=mask,
        uv=uv,
        seen=seen,
        anchor=uv + offset,
        learned=learned,
        regions=view.features[1].regions if view.features is not None else None,
        domain=(seen > 0) & (_sample(mask, uv) > 0.5),
        w=weight,
        rays=rays,
    )


def _search(p, normal, a, b, ids, xy, grid, travel):
    """Intersect anchor rays with local tangent planes, search peer epipolar lines."""
    import cv2

    cam = a["cam"]
    m = cam[:2, :3] - xy[:, :, None] * cam[2, :3]
    depth = p @ cam[2, :3] + cam[2, 3]
    mat = np.concatenate((m, normal[:, None, :]), axis=1)
    lift = np.linalg.pinv(mat)[:, :, :2] * depth[:, None, None]
    q = p + (lift @ (xy - a["uv"][ids])[..., None]).squeeze(-1)
    peer = b["cam"]
    z = q @ peer[2, :3] + peer[2, 3]
    ok = (z > 1e-8) & ((q @ cam[2, :3] + cam[2, 3]) > 1e-8)
    q[~ok] = p[~ok]
    center, j = project_camera(q, peer)
    axis = (j @ np.cross(m[:, 0], m[:, 1])[..., None]).squeeze(-1)
    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-12)
    # Differential of the projected tangent patch at the new anchor.
    scale = (q @ cam[2, :3] + cam[2, 3]) / depth
    warp = (j @ lift) * scale[:, None, None]
    sv = np.linalg.svd(warp, compute_uv=False)
    ok &= (sv[:, 0] < 3.0) & (sv[:, 1] > 0.33) & (np.linalg.det(warp) > 0)
    # Start at the closest point on the epipolar line to the original peer UV.
    base = b["uv"][ids]
    center += axis * ((base - center) * axis).sum(1, keepdims=True)
    steps = np.arange(-travel, travel + 1)
    candidate = center[:, None, :] + steps[None, :, None] * axis[:, None, :]
    ref = xy[:, None, :] + grid
    other = candidate[:, :, None, :] + (grid @ warp.transpose(0, 2, 1))[:, None, :, :]

    def sample(im, coords):
        shape = coords.shape[:-1]
        arr = coords.reshape(len(p), -1, 2).astype("f")
        return cv2.remap(im, arr, None, cv2.INTER_LINEAR).reshape(shape).astype("f")

    # Exclude background and occluded texture inside the patch, not only at its center.
    wa = sample(a["mask"], ref)
    wb = sample(b["mask"], other)
    w = wa[:, None, :] * wb
    mass = w.sum(2)
    w /= np.maximum(mass[:, :, None], 1e-6)
    x = sample(a["ref"], ref)[:, None, :]
    y = sample(b["ref"], other)
    x = x - (x * w).sum(2, keepdims=True)
    y = y - (y * w).sum(2, keepdims=True)
    vx = (x * x * w).sum(2)
    vy = (y * y * w).sum(2)
    corr = (x * y * w).sum(2) / np.sqrt(np.maximum(vx * vy, 1e-8))
    support = (
        (mass >= 0.55 * len(grid))
        & (vx > 9)
        & (vy > 9)
        & (sample(b["mask"], candidate) > 0.05)
    )
    score = np.where(support, corr, -2.0)
    k = score.argmax(1)
    r = np.arange(len(p))
    peak = score[r, k]
    rivals = np.where(np.abs(steps[None, :] - steps[k, None]) > 2, score, -2.0).max(1)
    ok &= (
        (k > 0)
        & (k < len(steps) - 1)
        & (peak > 0.70)
        & (peak - rivals > 0.045)
        & (rivals > -2)
    )
    k = k.clip(1, len(steps) - 2)
    left, right = score[r, k - 1], score[r, k + 1]
    ok &= (left > -2) & (right > -2)
    sub = (0.5 * (right - left) / np.maximum(2 * peak - left - right, 1e-6)).clip(
        -0.5, 0.5
    )
    uv = candidate[r, k] + axis * sub[:, None]
    ok &= np.linalg.norm(uv - base, axis=1) <= travel
    return uv, np.where(ok, peak * np.clip((peak - rivals) / 0.22, 0, 1), 0.0)


def match_surface(
    vertices,
    faces,
    views,
    *,
    selection=True,
    radius=5,
    travel=8,
    cycle=1.0,
    min_angle=8.0,
    tolerance=1.0,
    min_confidence=0.12,
):
    """Return fit_regions-ready tracks, quality weights and compact diagnostics.

    views maps distinct names to TrackView. The rendered source and reference
    image in each view must already share a calibrated pixel frame. All searches
    are local. Selection is a boolean vertex mask. Scores are not probabilities.
    """
    p = np.asarray(vertices, float)
    f = np.asarray(faces)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("finite XYZ expected")
    sig = geometry_signature(p)
    topo = topology(len(p), f)
    if (
        len(views) < 2
        or not isinstance(radius, int)
        or not 2 <= radius <= 12
        or not isinstance(travel, int)
        or not 4 <= travel <= 24
        or not np.isfinite([cycle, min_angle, tolerance, min_confidence]).all()
        or min(cycle, tolerance) <= 0
        or not 0 < min_angle < 90
        or not 0 < min_confidence <= 1
    ):
        raise ValueError("invalid tracking controls or insufficient views")
    sel = np.broadcast_to(selection, (len(p),))
    if sel.dtype.kind != "b":
        raise ValueError("expected boolean selection")
    data = {}
    for name, v in views.items():
        if (
            not isinstance(name, str)
            or not name
            or v.hits.topology != topo
            or v.hits.geometry != sig
        ):
            raise ValueError("expected named observations bound to current surface")
        data[name] = _prepare(p, v, radius, travel, cycle, sel)
    normal = np.zeros_like(p)
    u, v, w = p[f].transpose(1, 0, 2)
    n = np.cross(v - u, w - u)
    for col in f.T:
        np.add.at(normal, col, n)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    grid = np.mgrid[-radius : radius + 1, -radius : radius + 1].reshape(2, -1)[::-1].T
    best = np.zeros(len(p))
    from_grid = np.zeros(len(p), bool)
    point = p.copy()
    quality = {name: np.zeros(len(p)) for name in views}
    targets = {name: np.full((len(p), 2), np.nan) for name in views}
    pairs = []
    eligible_any = np.zeros(len(p), bool)
    domain = np.zeros(len(p), bool)
    for left, right in combinations(views, 2):
        a, b = data[left], data[right]
        dot = np.abs((a["rays"] * b["rays"]).sum(1))
        eligible = (
            (a["seen"] > 0) & (b["seen"] > 0) & (dot < np.cos(np.deg2rad(min_angle)))
        )
        for view in (a, b):
            eligible &= abs((view["rays"] * normal).sum(1)) > 0.24
        anchor_a = np.where(
            a["learned"] ^ b["learned"],
            (b["learned"] & (a["w"] > 0.05)) | (a["learned"] & (b["w"] <= 0.05)),
            a["w"] >= b["w"],
        )
        domain |= eligible & a["domain"] & b["domain"]
        eligible_any |= eligible
        row = dict(
            views=[left, right],
            visible=int(eligible.sum()),
            anchored=0,
            reciprocal=0,
            geometry_passed=0,
            semantic_veto=0,
            accepted=0,
        )
        pairs.append(row)
        for i, j, primary in [(left, right, anchor_a), (right, left, ~anchor_a)]:
            src, dst = data[i], data[j]
            chosen = np.flatnonzero(eligible & primary & (src["w"] > 0.05))
            row["anchored"] += len(chosen)
            batch = max(16, 300000 // (len(grid) * (2 * travel + 1)))
            for start in range(0, len(chosen), batch):
                ids = chosen[start : start + batch]
                x = src["anchor"][ids]
                y, w1 = _search(p[ids], normal[ids], src, dst, ids, x, grid, travel)
                keep = w1 > 0
                if not keep.any():
                    continue
                ids, x, y, w1 = ids[keep], x[keep], y[keep], w1[keep]
                back, w2 = _search(p[ids], normal[ids], dst, src, ids, y, grid, travel)
                err = np.linalg.norm(back - x, axis=1)
                keep = (w2 > 0) & (err < cycle)
                row["reciprocal"] += int(keep.sum())
                # A confident independent render-to-target match can veto a false peak.
                independent = np.linalg.norm(y - dst["anchor"][ids], axis=1)
                keep &= (
                    dst["learned"][ids]
                    | (dst["w"][ids] < 0.35)
                    | (independent <= 2 * tolerance)
                )
                if not keep.any():
                    continue
                ids, x, y, err = ids[keep], x[keep], y[keep], err[keep]
                fit = fuse_vertices(
                    p[ids],
                    [
                        (src["cam"], x - src["uv"][ids], 1.0),
                        (dst["cam"], y - dst["uv"][ids], 1.0),
                    ],
                    tolerance=tolerance,
                    min_angle=min_angle,
                    damping=0.0,
                )
                agreement = _agreement(src, dst, x, y)
                row["geometry_passed"] += int(fit["accepted"].sum())
                row["semantic_veto"] += int((fit["accepted"] & (agreement == 0)).sum())
                score = (
                    np.sqrt(w1[keep] * w2[keep])
                    * src["w"][ids]
                    * dst["seen"][ids]
                    * _sample(dst["mask"], y)
                    * agreement
                    * np.sqrt(1 - (err / cycle) ** 2)
                    * np.minimum(1, np.sqrt(np.maximum(0, 1 - dot[ids] ** 2)) / 0.5)
                    / np.hypot(1, fit["error"] / tolerance)
                ).clip(0, 1)
                valid = fit["accepted"] & (score >= min_confidence)
                row["accepted"] += int(valid.sum())
                update = valid & (score > best[ids])
                use = ids[update]
                best[use] = score[update]
                from_grid[use] = src["learned"][use]
                point[use] = p[use] + fit["offset"][update]
                # Keep a single winning pair per vertex. Re-test additional
                # observations against it instead of counting pairwise votes.
                for name in data:
                    quality[name][use] = 0
                    targets[name][use] = np.nan
                quality[i][use] = quality[j][use] = score[update]
                targets[i][use], targets[j][use] = x[update], y[update]
    active = best > 0
    if len(data) > 2:
        for name, view in data.items():
            independent = active & (quality[name] == 0) & (view["w"] >= min_confidence)
            for peer, values in quality.items():
                if peer != name:
                    dot = np.abs((view["rays"] * data[peer]["rays"]).sum(1))
                    independent &= (values == 0) | (dot < np.cos(np.deg2rad(min_angle)))
            ids = np.flatnonzero(independent)
            if not len(ids):
                continue
            uv = project_camera(point[ids], view["cam"])[0]
            discrepancy = np.linalg.norm(uv - view["anchor"][ids], axis=1)
            weight = np.minimum(best[ids], view["w"][ids]) / np.hypot(
                1, discrepancy / tolerance
            )
            for peer, values in quality.items():
                use = values[ids] > 0
                if use.any():
                    weight[use] *= _agreement(
                        view,
                        data[peer],
                        view["anchor"][ids[use]],
                        targets[peer][ids[use]],
                    )
            use = (discrepancy <= tolerance) & (weight >= min_confidence)
            quality[name][ids[use]] = weight[use]
            targets[name][ids[use]] = view["anchor"][ids[use]]
    matches = []
    for name, view in views.items():
        ids = view.hits.ids[:, 0]
        matches.append(VertexTracks(view.hits, targets[name][ids], quality[name][ids]))
    support = sum((values > 0).astype(int) for values in quality.values())
    return dict(
        matches=matches,
        confidence=best,
        feature_seeded=from_grid,
        domain=domain,
        report=dict(
            anchors={k: int((v["w"] > 0.05).sum()) for k, v in data.items()},
            feature_anchors={k: int(v["learned"].sum()) for k, v in data.items()},
            feature_seeded=int(from_grid.sum()),
            pairs=pairs,
            eligible=int(eligible_any.sum()),
            accepted=int(active.sum()),
            three_or_more=int((support >= 3).sum()),
            median_score=float(np.median(best[active])) if active.any() else 0.0,
        ),
    )
