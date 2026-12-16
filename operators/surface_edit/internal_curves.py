"""Cross-view constraints on visible material strokes inside a mesh silhouette."""

from dataclasses import dataclass
import numpy as np
from scipy import sparse as sp

from .dense import track_vertices, fuse_vertices
from .graph import _block
from .graph_fit import _section_rows
from .observations import _unit, geometry_signature, topology
from .profile_features import ProfileFeatures, profile_rows
from .projection import project_camera
from .relief import _frame
from .sliding import NoVisibleEdge
from .tracks import _sample


@dataclass(frozen=True)
class InternalCurve:
    """Ordered triangle samples shared by every camera. Zero confidence splits a run."""

    ids: np.ndarray
    bary: np.ndarray
    observations: tuple
    topology: str
    geometry: bytes
    features: ProfileFeatures | None = None

    def points(self, vertices):
        return np.einsum("ij,ijk->ik", self.bary, np.asarray(vertices)[self.ids])

    @property
    def support(self):
        return np.sum([w > 0 for _, _, w in self.observations], axis=0)


def _stroke(path):
    xy = np.asarray(path, float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2 or not np.isfinite(xy).all():
        raise ValueError("expected an ordered pixel polyline")
    lengths = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    if np.any(lengths <= 0):
        raise ValueError("duplicate stroke points")
    t = np.r_[0.0, lengths.cumsum()]
    s = np.linspace(0, t[-1], int(np.ceil(t[-1])) + 1)
    uv = np.rint(np.column_stack([np.interp(s, t, v) for v in xy.T])).astype(int)
    return uv[np.r_[True, np.any(np.diff(uv, axis=0) != 0, axis=1)]]


def track_internal_curves(
    vertices,
    faces,
    views,
    anchor,
    strokes,
    *,
    features=None,
    radius=6,
    cycle=1.0,
    travel=12.0,
    tolerance=1.25,
    min_angle=12.0,
):
    """Lift named strokes in one source image, then track and verify in multiple views.

    Each TrackView needs full-resolution pixel hits on the same rest surface.
    Source and target must be registered grayscale byte images in each camera.
    A missing anchor hit splits support. A hidden point cannot supply a vote.
    """
    p = np.asarray(vertices, float)
    tag = topology(len(p), faces)
    sig = geometry_signature(p)
    if (
        anchor not in views
        or len(views) < 2
        or not strokes
        or not isinstance(radius, int)
        or radius < 2
        or not np.isfinite([travel, cycle, tolerance, min_angle]).all()
        or min(travel, cycle, tolerance, min_angle) <= 0
        or min_angle >= 90
        or (features is not None and not isinstance(features, ProfileFeatures))
    ):
        raise ValueError("invalid curve observations or thresholds")
    for view in views.values():
        h = view.hits
        if (
            h.uv is not None
            or h.topology != tag
            or h.geometry != sig
            or np.shape(view.source) != h.shape
            or np.shape(view.target) != h.shape
        ):
            raise ValueError("need registered raster hits on the input mesh")
    ref = views[anchor].hits
    lookup = np.full(ref.shape, -1, int)
    lookup[tuple(ref.xy.T[::-1])] = np.arange(len(ref.xy))
    indices = []
    for line in strokes.values():
        path = np.asarray(line, float)
        if (
            path.ndim != 2
            or path.shape[1] != 2
            or np.any(path < 0)
            or np.any(path > np.array(ref.shape[::-1]) - 1)
        ):
            raise ValueError("stroke outside image")
        coords = _stroke(path)
        idx = lookup[tuple(coords.T[::-1])]
        if (idx >= 0).sum() < 3:
            raise ValueError("need at least three visible surface samples per stroke")
        indices.append(idx)
    index = np.concatenate(indices)
    # Invalid rows carry a harmless placeholder and zero weight in all cameras.
    ids = ref.ids[index.clip(0)]
    bary = ref.bary[index.clip(0)]
    points = np.einsum("ij,ijk->ik", bary, p[ids])
    votes = _material_votes(p, points, views, index >= 0, radius, cycle, travel)
    fused = fuse_vertices(points, votes, tolerance=tolerance, min_angle=min_angle)
    valid = fused["accepted"]
    result = {}
    start = 0
    for name, ii in zip(strokes, indices):
        ix = slice(start, start + len(ii))
        obs = []
        for m, d, w in votes:
            trust = np.where(valid[ix] & (w[ix] > 0.05), w[ix], 0.0)
            obs.append((m.copy(), project_camera(points[ix], m)[0] + d[ix], trust))
        result[name] = InternalCurve(ids[ix], bary[ix], tuple(obs), tag, sig, features)
        start += len(ii)
    return result


def _material_votes(p, points, views, present, radius, cycle, travel):
    """Share the same occlusion and round-trip tests across strokes and sections."""
    votes = []
    for view in views.values():
        hits = view.hits
        m = hits.camera
        uv, J = project_camera(points, m)
        forward = _frame(m)[2]
        visible_z = _sample(hits.project(p @ forward), uv)
        pitch = 1.0 / np.maximum(np.linalg.norm(J, axis=2).mean(1), 1e-10)
        visible = present & (abs(visible_z - points @ forward) <= 1.5 * pitch)
        src = _sample(_unit(view.source_region, hits.shape), uv)
        _, delta, w = track_vertices(
            points,
            m,
            view.source,
            view.target,
            visible & (src > 0),
            radius=radius,
            cycle=cycle,
            travel=travel,
        )
        dst = _sample(_unit(view.target_region, hits.shape), uv + delta)
        votes.append((m, delta, w * src * dst))
    return votes


def _runs(uv, weight):
    """Only interpolate within contiguous, monotone target segments."""
    good = np.flatnonzero(weight > 0)
    for ids in np.split(good, np.flatnonzero(np.diff(good) > 1) + 1):
        if len(ids) < 5:
            continue
        chord = uv[ids[-1]] - uv[ids[0]]
        length = np.linalg.norm(chord)
        if length < 3:
            continue
        tangent = chord / length
        normal = np.array([-tangent[1], tangent[0]])
        delta = np.diff(uv[ids], axis=0)
        skip = (delta @ tangent <= 0.02) | (np.linalg.norm(delta, axis=1) > 3.0)
        for part in np.split(ids, np.flatnonzero(skip) + 1):
            if len(part) < 5:
                continue
            t = uv[part] @ tangent
            s = np.arange(t[0] + 0.25, t[-1] - 0.25, 1.0)
            if len(s) < 5:
                continue
            height = np.interp(s, t, uv[part] @ normal)
            target = s[:, None] * tangent + height[:, None] * normal
            yield (
                part,
                target,
                np.tile(normal, (len(s), 1)),
                np.interp(s, t, weight[part]),
            )


def _curve_terms(p, curve):
    points = curve.points(p)
    n = len(points)
    lift = sp.csr_matrix(
        (curve.bary.ravel(), curve.ids.ravel(), 3 * np.arange(n + 1)), shape=(n, len(p))
    )
    lift = sp.kron(lift, sp.eye(3), format="csr")
    support = curve.support
    for cam, uv, w in curve.observations:
        weight = np.where(support >= 2, w / np.maximum(1, support), 0.0)
        keep = weight > 0
        if not keep.any():
            continue
        pred, j = project_camera(points, cam)
        pitch = 1.0 / np.median(np.linalg.norm(j[keep], axis=2))
        # Two independent coordinates constrain tangential drift of material points.
        M = _block(
            curve.ids[keep], j[keep, None] * curve.bary[keep, :, None, None], len(p)
        )
        yield M, (pred[keep] - uv[keep]).ravel(), weight[keep].repeat(2), pitch, "point"
        if curve.features is None:
            continue
        for part, target, directions, conf in _runs(uv, weight):
            edges = np.column_stack((part[:-1], part[1:]))
            try:
                selected, pair, J, r = _section_rows(
                    points, cam, edges, target, directions, conf
                )
            except NoVisibleEdge:
                continue
            M = _block(pair, J, n) @ lift
            for R, e, a, kind in profile_rows(
                target, directions, selected, r[:, 0], conf, curve.features
            ):
                yield R @ M, e, a, pitch, kind


def curve_system(p, curves, B, strength, trace):
    rows = []
    rhs = []
    for curve in curves:
        for A, err, w, pitch, kind in _curve_terms(p, curve):
            robust = np.sqrt(w * np.minimum(1.0, 3.0 / np.maximum(abs(err), 1e-12)))
            cap = np.maximum(1.0, pitch * np.sqrt(A.multiply(A).sum(axis=1).A1) / 2)
            gain = np.sqrt(strength * pitch) * pitch * robust / cap
            rows.append(sp.diags(gain) @ A @ B)
            rhs.append(-gain * err)
            key = "internal_" + kind + "_rows"
            trace[key] = trace.get(key, 0) + len(err)
    return (sp.vstack(rows, format="csr"), np.concatenate(rhs)) if rows else None
