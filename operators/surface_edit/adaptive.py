"""Multiview free-form refinement from explicit, registered pixel matches."""

import numpy as np
from scipy.sparse.csgraph import dijkstra

from .graph_fit import fit_graph, view_system
from .observations import geometry_signature, topology
from .projection import project_camera, landmark_offsets
from .quality import inspect_surface
from .tracks import VertexTracks
from .graph import _graph


def _extend(
    p, f, direct, allowed, *, radius, region_ids=None, min_cos=0.7, domain=True
):
    """Extend control support only along short, continuous, in-region paths."""
    if not np.isfinite(radius) or radius <= 0 or not 0 <= min_cos <= 1:
        raise ValueError("invalid propagation bounds")
    labels = np.zeros(len(p), int) if region_ids is None else np.asarray(region_ids)
    valid = np.broadcast_to(domain, (len(p),))
    if (
        labels.shape != (len(p),)
        or labels.dtype.kind not in "iu"
        or valid.dtype.kind != "b"
    ):
        raise ValueError("integer region IDs and boolean domain expected")
    _, _, edges, g = _graph(p, f)
    u, v, w = p[f].transpose(1, 0, 2)
    normal = np.zeros_like(p)
    area_normal = np.cross(v - u, w - u)
    for col in f.T:
        np.add.at(normal, col, area_normal)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-15)
    i, j = edges.T
    cos = (normal[i] * normal[j]).sum(1)
    usable = allowed & valid
    keep = usable[i] & usable[j] & (labels[i] == labels[j]) & (cos >= min_cos)
    # _graph returns distinct lexicographically sorted edges, in CSR order.
    g.data[~keep] = 0
    g.eliminate_zeros()
    dist = dijkstra(
        g, directed=False, indices=np.flatnonzero(direct), min_only=True, limit=radius
    )
    s = np.clip(1 - dist / radius, 0, 1)
    return s * s * (3 - 2 * s), g


def _scatter(points, observations):
    """Per-camera mean reprojection vector and support at each vertex."""
    for camera, ids, bary, target, confidence in observations:
        uv, _ = project_camera((points[ids] * bary[:, :, None]).sum(1), camera)

        def scatter(values):
            return np.bincount(
                ids.ravel(), (bary * values[:, None]).ravel(), minlength=len(points)
            )

        n = scatter(confidence)
        offsets = np.stack(
            [scatter(confidence * col) for col in (target - uv).T], axis=1
        )
        yield camera, offsets / np.maximum(n[:, None], 1e-12), np.minimum(1.0, n)


def _consensus(p, rows, tolerance, parallax):
    # A repeated view, or pure camera roll, provides no stereo depth.
    valid = np.zeros(len(p), bool)
    rays = []
    for camera, _, weight in rows:
        _, jac = project_camera(p, camera)
        direction = np.cross(jac[:, 0], jac[:, 1])
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-15)
        for previous, seen in rays:
            valid |= (
                seen
                & (weight > 0)
                & (np.abs((previous * direction).sum(1)) < np.cos(np.deg2rad(parallax)))
            )
        rays.append((direction, weight > 0))
    feasible = valid.copy()
    if valid.any():
        subset = [(m, d[valid], w[valid]) for m, d, w in rows]
        step = landmark_offsets(p[valid], subset)
        for m, d, w in subset:
            _, jac = project_camera(p[valid], m)
            residual = np.linalg.norm(np.einsum("nij,nj->ni", jac, step) - d, axis=1)
            feasible[valid] &= (w <= 0) | (residual <= tolerance)
    return valid, feasible


def fit_regions(
    vertices,
    faces,
    atlas,
    keys,
    matches,
    levels,
    *,
    noise_px=0.4,
    consistency_px=1.5,
    parallax_deg=3.0,
    pins=(),
    guard=None,
    cutoff_px=4.0,
    propagation=None,
):
    """Solve a union of soft regions, without an identity or expression basis.

    Each match is a VertexTracks from match_surface or
    (Hits, HxWx2 absolute target coordinates, HxW confidence).
    The registered source pixels belong to the input geometry. No RGB residual
    is interpreted as motion. Reobserve after changing geometry or visibility.
    The schedule uses mesh-space radii and pixel-space error thresholds.
    Optional propagation extends deformation support, never the measured matches.
    """
    p, f = np.asarray(vertices, float), np.asarray(faces)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not np.isfinite(p).all()
        or topology(len(p), f) != atlas.topology
    ):
        raise ValueError("region topology or geometry mismatch")
    if (
        not np.isfinite([noise_px, consistency_px, parallax_deg, cutoff_px]).all()
        or noise_px < 0
        or consistency_px <= 0
        or not 0 < parallax_deg < 90
        or cutoff_px <= 0
    ):
        raise ValueError("invalid observation tolerances")
    keys = [keys] if isinstance(keys, str) else list(keys)
    if not keys:
        raise ValueError("choose at least one region")
    fields = [atlas.field(k) for k in keys]
    mobility = np.maximum.reduce(
        [r["value"] * np.minimum(1, r["support"]) for r in fields]
    )
    lock = np.asarray(pins)
    if lock.size:
        if (
            lock.ndim != 1
            or lock.dtype.kind not in "iu"
            or lock.min() < 0
            or lock.max() >= len(p)
        ):
            raise ValueError("invalid pin indices")
        mobility[lock] = 0
    obs = []
    guard = dict(guard or {})
    signature = geometry_signature(p)
    for match in matches:
        automatic = isinstance(match, VertexTracks)
        if propagation is not None and not automatic:
            raise ValueError("propagation requires vertex tracks")
        if automatic:
            hits = match.hits
        else:
            hits, target, confidence = match
        if hits.topology != atlas.topology:
            raise ValueError("observation topology mismatch")
        if hits.geometry != signature:
            raise ValueError("stale source geometry, reobserve before fitting")
        if automatic:
            m, ids, b, t, w = match.correspondences()
            if len(ids):
                guard.setdefault("min_normal_dot", 0.5)
        else:
            m, ids, b, t, w = hits.correspondences(target, confidence=confidence)
        if not len(ids):
            continue
        source = project_camera((p[hits.ids] * hits.bary[:, :, None]).sum(1), m)[0]
        xy = hits.xy if hits.uv is None else hits.uv
        if not np.allclose(source, xy, atol=1e-4, rtol=0):
            raise ValueError("stale source projections")
        obs.append((m, ids, b, t, w))
    stereo, ok = _consensus(p, list(_scatter(p, obs)), consistency_px, parallax_deg)
    selected = mobility > 0
    report = dict(
        selected=int(selected.sum()),
        unsupported=int((selected & ~stereo).sum()),
        conflicting=int((selected & stereo & ~ok).sum()),
        levels=[],
    )
    direct = selected & ok
    report["direct"] = int(direct.sum())
    graph = None
    if propagation is not None and direct.any():
        seen = np.logical_or.reduce(
            [(r["views"] >= 2) & (r["value"] > 0) for r in fields]
        )
        influence, graph = _extend(
            p, f, direct, selected & seen & (~stereo | ok), **propagation
        )
        mobility *= influence
    else:
        mobility[~ok] = 0
    active = mobility > 0
    report["indirect_support"] = int((active & ~direct).sum())

    def unchanged(reason):
        return dict(
            positions=p.copy(),
            history=[],
            report=dict(report, status=reason, propagated=0),
            direct=direct,
            propagated=np.zeros(len(p), bool),
        )

    if not active.any():
        return unchanged("no_consensus")
    # Include every incident triangle so the guard checks the join to fixed skin.
    used = f[active[f].any(1)]
    subset, inverse = np.unique(used, return_inverse=True)
    tri = inverse.reshape(-1, 3)
    local = np.full(len(p), -1, int)
    local[subset] = np.arange(len(subset))
    q = p[subset]
    observations = []
    for m, ids, b, t, w in obs:
        influence = (b * mobility[ids]).sum(1)
        keep = influence > 0
        if keep.any():
            observations.append(
                (m, local[ids[keep]], b[keep], t[keep], w[keep] * influence[keep])
            )

    def system(x, index):
        return view_system(x, tri, observations, cutoff=cutoff_px)

    def refine(x, index, level, g):
        errors = np.maximum.reduce(
            [
                np.linalg.norm(d, axis=1) * (w > 0)
                for _, d, w in _scatter(x, observations)
            ]
        )
        seeds = (errors > noise_px) & active[subset]
        if not seeds.any():
            return np.zeros(len(q))
        # Keep the coarse motion coherent. Each finer scale adds support
        # only near remaining disagreements, by connected surface distance.
        radius = 2.5 * level.spacing
        if index == 0:
            weight = np.ones(len(q))
        else:
            distances = dijkstra(
                g,
                directed=False,
                indices=np.flatnonzero(seeds),
                min_only=True,
                limit=radius,
            )
            s = np.clip(2 - 2 * distances / radius, 0, 1)
            weight = s * s * (3 - 2 * s)
        report["levels"].append(
            dict(
                spacing=float(level.spacing),
                seeds=int(seeds.sum()),
                active=int(((weight > 0) & active[subset]).sum()),
            )
        )
        return weight

    def rms(x):
        errors = []
        for m, ids, b, t, w in observations:
            v = (x[ids] * b[:, :, None]).sum(1)
            errors.append(
                np.sqrt(
                    np.average(((project_camera(v, m)[0] - t) ** 2).sum(1), weights=w)
                )
            )
        return np.asarray(errors)

    levels = list(levels)
    if not levels:
        raise ValueError("empty graph schedule")
    before = rms(q)
    res = fit_graph(
        q,
        tri,
        system,
        levels,
        mobility=mobility[subset],
        guard=guard,
        refinement=refine,
        control_graph=None if graph is None else graph[subset][:, subset],
        checks=[(o, noise_px) for o in observations],
    )
    after = rms(res["positions"])
    trial = p.copy()
    trial[subset] = res["positions"]
    report.update(rms_before_px=before.tolist(), rms_trial_px=after.tolist())
    if not res["history"]:
        return unchanged("within_noise")
    if np.linalg.norm(after) >= np.linalg.norm(before) or np.any(
        after > before + noise_px
    ):
        return unchanged("no_improvement")
    check = inspect_surface(q, res["positions"], tri, strict=False)
    if not check["within_bounds"]:
        return unchanged("guard_rejected")
    report.update(
        status="accepted",
        changed=int(np.any(trial != p, axis=1).sum()),
        propagated=int((np.any(trial != p, axis=1) & ~direct).sum()),
        min_normal_dot=check["normal_dot_min"],
    )
    return dict(
        positions=trial,
        history=res["history"],
        report=report,
        direct=direct,
        propagated=np.any(trial != p, axis=1) & ~direct,
    )
