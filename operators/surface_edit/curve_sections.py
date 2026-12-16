"""Material cross sections on an observed triangle mesh, in world units."""

from dataclasses import dataclass
import numpy as np
from scipy import sparse as sp

from .dense import fuse_vertices
from .graph import _graph, _distance
from .internal_curves import InternalCurve, _material_votes
from .observations import topology, geometry_signature
from .surface_arap import _indices


@dataclass(frozen=True)
class CurveSections:
    """One frame per station. Columns are tangent, cross-stroke and outward normal."""

    origins: np.ndarray
    frames: np.ndarray
    station: np.ndarray
    offset: np.ndarray
    rows: sp.csr_matrix
    local_delta: np.ndarray
    confidence: np.ndarray
    area: np.ndarray
    topology: str
    geometry: bytes

    def validate(self, vertices, faces):
        if self.topology != topology(
            len(vertices), faces
        ) or self.geometry != geometry_signature(vertices):
            raise ValueError("sections require original source geometry and topology")

    def profile(self, scale):
        """Fit local linear displacement profiles, splitting at missing measurements."""
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("expected positive profile scale")
        good = np.flatnonzero(self.confidence > 0)
        result = np.zeros_like(self.local_delta)
        cut = (np.diff(good) != 1) | (np.diff(self.station[good]) != 0)
        for ids in np.split(good, np.flatnonzero(cut) + 1):
            if len(ids) < 3:
                result[ids] = self.local_delta[ids]
                continue
            s = self.offset[ids]
            d = (s[None, :] - s[:, None]) / scale
            w = self.confidence[ids] * np.exp(-0.5 * d**2)
            # Intercept of the weighted line at each evaluation point. Preserve
            # translations and linear shear even on one-sided boundary samples.
            first = (w * d).sum(1)
            second = (w * d * d).sum(1)
            kernel = w * (second[:, None] - d * first[:, None])
            total = kernel.sum(1)
            ok = total > 1e-14
            result[ids] = self.local_delta[ids]
            result[ids[ok]] = (kernel[ok] @ self.local_delta[ids]) / total[ok, None]
        return result

    def system(self, rest, current, scale, strength):
        """Anisotropic XYZ residuals on sparse barycentric rows."""
        ids = np.flatnonzero(self.confidence > 0)
        frame = self.frames[self.station[ids]]
        rows = self.rows[ids]
        local = self.profile(scale)[ids]
        residual = local - np.einsum("nji,nj->ni", frame, rows @ (current - rest))
        weight = strength * self.area[ids] * self.confidence[ids]
        # Downweight inconsistent whole vectors, not the components separately.
        weight /= np.hypot(1, np.linalg.norm(residual, axis=1) / scale)
        # Motion along the stroke is least identifiable by local optical flow.
        gain = np.sqrt(weight[:, None] * np.array([0.35, 1.0, 1.0]))
        blocks = frame.transpose(0, 2, 1) * gain[:, :, None]
        rot = sp.bsr_matrix(
            (blocks, np.arange(len(ids)), np.arange(len(ids) + 1)),
            shape=(3 * len(ids), 3 * len(ids)),
        )
        return rot @ sp.kron(rows, sp.eye(3), format="csr"), (gain * residual).ravel()


def _stations(curve, p, normals, step):
    points = curve.points(p)
    valid = np.flatnonzero(curve.support >= 2)
    # Stroke gaps may hold arbitrary placeholder coordinates.
    gap = np.diff(valid) != 1
    length = np.linalg.norm(np.diff(points[valid], axis=0), axis=1)
    if not len(length):
        return
    gap |= length > 4 * max(step, np.median(length[~gap]) if (~gap).any() else 0)
    for run in np.split(valid, np.flatnonzero(gap) + 1):
        if len(run) < 3:
            continue
        pos = points[run]
        arc = np.r_[0.0, np.linalg.norm(np.diff(pos, axis=0), axis=1).cumsum()]
        for i, k in enumerate(run):
            a = max(0, np.searchsorted(arc, arc[i] - step, side="right") - 1)
            b = min(len(run) - 1, np.searchsorted(arc, arc[i] + step))
            normal = curve.bary[k] @ normals[curve.ids[k]]
            if np.linalg.norm(normal) < 1e-8:
                continue
            normal /= np.linalg.norm(normal)
            cross = np.cross(normal, pos[b] - pos[a])
            if np.linalg.norm(cross) < 1e-10:
                continue
            cross /= np.linalg.norm(cross)
            tangent = np.cross(cross, normal)
            width = 0.5 * (arc[min(i + 1, len(run) - 1)] - arc[max(i - 1, 0)])
            if width > 0:
                yield k, pos[i], np.column_stack((tangent, cross, normal)), width


def _walk(p, f, incident, seed, origin, frame, step, count, sign):
    """Trace the cut through adjacent faces. Never jump to a nearby sheet.

    In each triangle the three barycentric coordinates are affine functions
    of signed distance in the tangent plane. The first zero is the exit edge.
    """
    candidates = seed
    distance = 0.0
    sample = 1
    visited = set()
    while sample <= count:
        best = None
        for i in candidates:
            if i in visited:
                continue
            xy = (p[f[i]] - origin) @ frame[:, :2]
            a, b = xy[1:] - xy[0]
            det = a[0] * b[1] - a[1] * b[0]
            if det <= 1e-8 * np.linalg.norm(a) * np.linalg.norm(b):
                continue
            # Invert the 2x2 map for the center and the cross-axis derivative.
            inv = np.array([[b[1], -b[0]], [-a[1], a[0]]]) / det
            uv = -inv @ xy[0]
            du = inv[:, 1] * sign
            start = np.array([1 - uv.sum(), *uv])
            slope = np.array([-du.sum(), *du])
            if (start + distance * slope).min() < -1e-7:
                continue
            dec = slope < 0
            end = np.min(-start[dec] / slope[dec])
            if end > distance + 1e-9 * step and (best is None or end > best[0]):
                best = end, i, start, slope
        if best is None:
            return
        end, i, start, slope = best
        visited.add(i)
        while sample <= count and sample * step <= end + 1e-9 * step:
            bary = np.maximum(start + sample * step * slope, 0)
            yield sign * sample * step, f[i], bary / bary.sum()
            sample += 1
        distance = end
        edge = f[i][start + end * slope > 1e-7]
        if not len(edge):
            return
        candidates = sorted(set.intersection(*(incident[u] for u in edge)))


def track_curve_sections(
    vertices,
    faces,
    views,
    curves,
    *,
    width,
    samples=6,
    radius=6,
    cycle=1.0,
    travel=12.0,
    tolerance=1.25,
    min_angle=12.0,
):
    """Sample both sides of each accepted stroke and track their own camera evidence.

    width is the half-width projected on the local cross axis. samples counts
    intervals per side. Returned rows are bound to the original mesh.
    """
    from .sheet import _normals

    p, f, _, _ = _graph(vertices, faces)
    tag, sig = topology(len(p), f), geometry_signature(p)
    curves = tuple(curves)
    if (
        not isinstance(samples, int)
        or samples < 1
        or not isinstance(radius, int)
        or radius < 2
        or len(views) < 2
        or not curves
        or not np.isfinite([width, cycle, travel, tolerance, min_angle]).all()
        or min(width, cycle, travel, tolerance, min_angle) <= 0
        or min_angle >= 90
    ):
        raise ValueError("invalid cross-section settings")
    if any(
        not isinstance(c, InternalCurve) or c.geometry != sig or c.topology != tag
        for c in curves
    ):
        raise ValueError("curves require matching source mesh")
    for v in views.values():
        h = v.hits
        if (
            h.uv is not None
            or h.geometry != sig
            or h.topology != tag
            or np.shape(v.source) != h.shape
            or np.shape(v.target) != h.shape
        ):
            raise ValueError("views require registered hits on the source mesh")
    normals = _normals(p, f)
    incident = [set() for _ in p]
    for i, tri in enumerate(f):
        for u in tri:
            incident[u].add(i)
    step = width / samples
    centers, frames, data = [], [], []
    for c in curves:
        for k, origin, frame, span in _stations(c, p, normals, step):
            tri, bary = c.ids[k], c.bary[k]
            # An anchor exactly on an edge or vertex can leave on either side.
            seed = sorted(set.intersection(*(incident[u] for u in tri[bary > 1e-7])))
            cut = [(0.0, tri, bary)]
            for sign in (-1, 1):
                cut.extend(
                    _walk(p, f, incident, seed, origin, frame, step, samples, sign)
                )
            if len(cut) < 2:
                continue
            for offset, ids, w in sorted(cut, key=lambda a: a[0]):
                data.append((len(centers), offset, ids, w, span * step))
            centers.append(origin)
            frames.append(frame)
    if not data:
        raise ValueError("no contiguous supported surface sections")
    station, offset, ids, bary, area = map(np.asarray, zip(*data))
    rows = sp.csr_matrix(
        (bary.ravel(), ids.ravel(), 3 * np.arange(len(data) + 1)),
        shape=(len(data), len(p)),
    )
    rows.eliminate_zeros()
    points = rows @ p
    votes = _material_votes(
        p, points, views, np.ones(len(points), bool), radius, cycle, travel
    )
    fit = fuse_vertices(points, votes, tolerance=tolerance, min_angle=min_angle)
    trust = np.mean([w for _, _, w in votes], axis=0)
    confidence = np.where(
        fit["accepted"], trust / (1 + (fit["error"] / tolerance) ** 2), 0.0
    )
    frames = np.asarray(frames)
    local = np.einsum("nji,nj->ni", frames[station], fit["offset"])
    return CurveSections(
        np.asarray(centers),
        frames,
        station,
        offset,
        rows,
        local,
        confidence,
        area,
        tag,
        sig,
    )


def refine_curve_sections(
    vertices,
    faces,
    sections,
    scales,
    *,
    falloff,
    limit,
    initial=None,
    pins=(),
    strength=4.0,
    iterations=3,
    normal_only=False,
):
    """Refine an existing estimate inside a compact geodesic neighborhood.

    Track against vertices. Only the correction relative to initial is
    regularized. Outside the falloff and at pinned vertices it is exactly zero.
    Set normal_only for depth priors with no tangential correspondence.
    """
    from .sheet import _solve, _normals, _basis

    rest, f, edges, graph = _graph(vertices, faces)
    sections.validate(rest, f)
    if not np.isfinite([falloff, strength]).all() or min(falloff, strength) <= 0:
        raise ValueError("expected positive falloff and strength")
    base = rest if initial is None else np.asarray(initial, float)
    if base.shape != rest.shape or not np.isfinite(base).all():
        raise ValueError("invalid initial estimate")
    rows = sections.rows[sections.confidence > 0]
    if not rows.shape[0]:
        raise ValueError("no supported section samples")
    distance = _distance(graph, np.unique(rows.indices), falloff)
    t = np.clip(1 - distance / falloff, 0, 1)
    mobility = t * t * (3 - 2 * t)
    mobility[_indices(pins, len(rest), "pin")] = 0
    observed = np.asarray(rows.T @ sections.confidence[sections.confidence > 0])
    normals = _normals(base, f)
    projection = _basis(normals) if normal_only else None

    def observe(cur, axis, mass, edges, scale):
        A, b = sections.system(rest, cur, scale, strength)
        if projection is not None:
            A = A @ projection
        return A, b, observed

    q, _, history = _solve(
        base,
        f,
        edges,
        normals,
        mobility,
        scales,
        iterations,
        observe,
        (),
        1.0,
        limit,
        0.15,
        vector_motion=not normal_only,
    )
    return dict(positions=q, history=history, mobility=mobility, observed=observed)
