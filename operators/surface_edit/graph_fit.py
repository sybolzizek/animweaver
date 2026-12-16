"""Coarse-to-fine, geometry-only registration of a shared triangle surface."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve

from .graph import _block, _graph
from .projection import InvalidDepth, _active_pixels, _edge_fraction, project_camera
from .sliding import NoVisibleEdge, sliding_edges
from .surface_arap import local_rotations


@dataclass(frozen=True)
class GraphLevel:
    spacing: float
    rigidity: float
    damping: float
    iterations: int = 4
    step: float = 0.8


def local_guard(
    rest, faces, current, proposal, *, area=0.27, stretch=(0.52, 1.8),
    repair_steps=0, min_normal_dot=0., projected_area=True
):
    """Limit offending patches relative to rest. Optional local diffusion repairs
    the displacement gradient before backtracking. Alpha denotes retained
    proposal weight, not a multiplier on the original vector after diffusion.
    """
    p, f, edges, g = _graph(rest, faces)
    return _guard(
        p,
        f,
        edges,
        g + g.T,
        current,
        proposal,
        area=area,
        stretch=stretch,
        repair_steps=repair_steps,
        min_normal_dot=min_normal_dot,
        projected_area=projected_area,
    )


def _guard(
    p,
    f,
    edges,
    adjacency,
    current,
    proposal,
    *,
    area=0.27,
    stretch=(0.52, 1.8),
    repair_steps=0,
    min_normal_dot=0.,
    projected_area=True,
    isolate=False,
):
    q, r = map(lambda x: np.asarray(x, float), (current, proposal))
    if any(x.shape != p.shape or not np.isfinite(x).all() for x in (q, r)):
        raise ValueError("invalid proposal")
    if not (
        0 < area < 1
        and 0 <= min_normal_dot <= 1
        and 0 < stretch[0] < 1 < stretch[1]
        and isinstance(repair_steps, int)
        and repair_steps >= 0
    ):
        raise ValueError("invalid guard bounds")
    a, b, c = f.T
    i, j = edges.T

    def normals(x):
        return np.cross(x[b] - x[a], x[c] - x[a])

    def lengths(x):
        return np.linalg.norm(x[i] - x[j], axis=1)

    n = normals(p)
    norm = np.linalg.norm(n, axis=1)
    minimum = area * (n * n).sum(1)
    length = lengths(p)

    def bad(x):
        h = lengths(x) / length
        trial = normals(x)
        dot = (trial * n).sum(1)
        # Sheet fitting bounds true area and rotation independently.
        if projected_area:
            flipped = dot < minimum
        else:
            flipped = (dot < 0) | (np.linalg.norm(trial, axis=1) < area * norm)
        if min_normal_dot:
            # A sparse spike can retain its projected area despite steep normals.
            flipped |= dot < (min_normal_dot - 1e-12) * norm * np.linalg.norm(trial, axis=1)
        return np.unique(
            np.r_[
                f[flipped].ravel(), edges[(h < stretch[0]) | (h > stretch[1])].ravel()
            ]
        )

    if bad(q).size:
        raise ValueError("initial vertices already violate guard")
    alpha = np.ones(len(p))
    # Preserve the common translation of a patch, even if its edges are
    # orders of magnitude smaller than that translation. Keep pins exact.
    if repair_steps:
        g = adjacency.copy()
        g.data = 1 / g.data
        avg = sp.diags(1 / np.maximum(np.asarray(g.sum(1)).ravel(), 1e-30)) @ g
        delta = r - q
        movable = np.any(delta != 0, axis=1)
        for _ in range(repair_steps):
            ids = bad(q + delta)
            if not len(ids):
                return q + delta, alpha
            ids = ids[movable[ids]]
            if not len(ids):
                break
            delta[ids] = 0.5 * (delta[ids] + avg[ids] @ delta)
            alpha[ids] *= 0.5
        r = q + delta
    backtrack = np.ones(len(p))
    if repair_steps:
        # A one-ring drop on a finely sampled surface can introduce a larger
        # strain than the original proposal. Fade over travel distance first.
        travel = np.linalg.norm(r - q, axis=1)
        for _ in range(10):
            result = q + (r - q) * backtrack[:, None]
            ids = bad(result)
            if not len(ids):
                return result, alpha * backtrack
            radius = 5.0 * travel[ids].max()
            if radius <= 0:
                break
            dist = dijkstra(adjacency, indices=ids, min_only=True, limit=radius)
            falloff = np.maximum(0., 1. - dist / radius)
            backtrack *= 1. - .22 * falloff**2 * (3. - 2. * falloff)
    for _ in range(12 if isolate else 80):
        result = q + (r - q) * backtrack[:, None]
        ids = bad(result)
        if not len(ids):
            return result, alpha * backtrack
        backtrack[ids] *= 0.5
        backtrack[backtrack < 1.0e-6] = 0
        # Feather the one-ring and recheck every affected face on the next pass.
        ring = adjacency[ids]
        np.minimum.at(
            backtrack,
            ring.indices,
            0.55 + 0.45 * np.repeat(backtrack[ids], np.diff(ring.indptr)),
        )
    # On long, dense patches the active violation can keep travelling along
    # the rim. Retry the repaired direction uniformly so adjacent vertices
    # never acquire a new discontinuity from different per-point step sizes.
    if isolate:
        # An active bound on a single patch can reduce the uniform retry to
        # almost zero. Freeze offending vertices, then taper *displacement*
        # over a geodesic band. Newly active bounds enlarge the frozen set.
        delta=r-q
        stuck=np.zeros(len(q),bool)
        radius=6.*max(np.linalg.norm(delta,axis=1).max(),np.median(adjacency.data))
        ids=bad(r)
        # Follow connected near-saturated edges, so a travelling boundary does
        # not advance only one vertex per retry on high-resolution sheets.
        from scipy.sparse.csgraph import connected_components
        ratio=lengths(q)/length
        tight=(ratio > stretch[1]*.995) | (ratio < stretch[0]*1.005)
        a0,b0=edges[tight].T
        links=sp.csr_matrix((np.ones(len(a0)),(a0,b0)),shape=adjacency.shape)
        _,components=connected_components(links,directed=False)
        for _ in range(8):
            stuck|=np.isin(components,components[ids])
            distance=dijkstra(adjacency,indices=np.flatnonzero(stuck),min_only=True,limit=radius)
            t=np.minimum(distance/radius,1.)
            keep=t*t*(3.-2.*t)
            candidate=q+keep[:,None]*delta
            ids=bad(candidate)
            if not len(ids):
                if np.any(candidate!=q):
                    return candidate,alpha*keep
                break
    for power in range(1, 25):
        factor = 0.5**power
        result = q + (r - q) * factor
        if not bad(result).size:
            return result, alpha * factor
    return q.copy(), np.zeros_like(alpha)


def _weights(g, spacing, order):
    # Bounded geodesic farthest sampling. Separate components cannot influence
    # each other, including two coincident sheets in a folded surface.
    nearest = np.full(g.shape[0], np.inf)
    rows = []
    cols = []
    values = []
    while nearest[order].max() > spacing:
        # Resolve equal distances (including the first seed and new islands)
        # by rest coordinates, independent of vertex numbering.
        index = order[nearest[order].argmax()]
        d = dijkstra(g, directed=False, indices=index, limit=2.5 * spacing)
        nearest = np.minimum(nearest, d)
        ids = np.flatnonzero(d < 2.5 * spacing)
        u = d[ids] / (2.5 * spacing)
        rows.extend(ids)
        cols.extend([len(values)] * len(ids))
        values.append((1 - u) ** 4 * (4 * u + 1))
    W = sp.csr_matrix(
        (np.concatenate(values), (rows, cols)), shape=(len(nearest), len(values))
    )
    sums = np.asarray(W.sum(1)).ravel()
    return sp.diags(1 / np.where(sums > 0, sums, 1.)) @ W


def section_matches(points, edges, camera, targets, normals):
    """Outermost intersection on each oriented image line, with surface weights.

    Supply the edges of an eligible patch only. Lines without hits are omitted.
    """
    uv, _ = project_camera(points, camera)
    edges = np.asarray(edges)
    targets, normals = map(lambda v: np.asarray(v, float), (targets, normals))
    if (
        targets.ndim != 2
        or targets.shape[1] != 2
        or normals.shape != targets.shape
        or not np.isfinite([targets, normals]).all()
        or edges.ndim != 2
        or edges.shape[1] != 2
        or not len(edges)
        or edges.dtype.kind not in "iu"
        or edges.min() < 0
        or edges.max() >= len(points)
    ):
        raise ValueError("invalid section samples")
    length = np.linalg.norm(normals, axis=1)
    if (length <= 0).any():
        raise ValueError("zero section normal")
    camera = np.asarray(camera, float)
    z = np.asarray(points) @ camera[2, :3] + camera[2, 3]
    index = []
    pairs = []
    bary = []
    for k, (t, n) in enumerate(zip(targets, normals / length[:, None])):
        side = (uv - t) @ np.array([-n[1], n[0]])
        a, b = side[edges].T
        hit = (a * b <= 0) & (np.abs(a - b) > 1e-10)
        if not hit.any():
            continue
        i, j = edges[hit].T
        w = a[hit] / (a[hit] - b[hit])
        h = np.argmax((uv[i] + w[:, None] * (uv[j] - uv[i])) @ n)
        u, v = i[h], j[h]
        r = _edge_fraction(w[h], z[u], z[v])
        index.append(k)
        pairs.append((u, v))
        bary.append((1 - r, r))
    if not index:
        raise NoVisibleEdge("no section hits")
    return np.asarray(index), np.asarray(pairs), np.asarray(bary)


def _landmarks(p, observation):
    cam, indices, bary, target, weight = observation
    ids = np.asarray(indices)
    b = np.asarray(bary, float)
    target = np.asarray(target, float)
    if (
        ids.ndim != 2
        or not ids.size
        or not np.issubdtype(ids.dtype, np.integer)
        or ids.shape != b.shape
        or ids.min() < 0
        or ids.max() >= len(p)
        or not np.allclose(b.sum(1), 1)
        or (b < 0).any()
        or target.shape != (len(ids), 2)
    ):
        raise ValueError("invalid surface landmarks")
    w = np.broadcast_to(np.asarray(weight, float), (len(ids),))
    if (
        not np.isfinite(w).all()
        or (w < 0).any()
        or not np.isfinite(target[w > 0]).all()
    ):
        raise ValueError("invalid landmark weights or pixels")
    uv, j = project_camera((p[ids] * b[:, :, None]).sum(1), cam)
    return ids, b, j, uv - np.where(w[:, None] > 0, target, uv), w


def _section_rows(p, cam, edges, target, normals, weight):
    """Sliding scanline residuals before robust weighting, indexed by input row."""
    if np.shape(normals) != np.shape(target):
        raise ValueError("section normals must match targets")
    target, _, active = _active_pixels(target, weight)
    if not len(target):
        return None
    normals = np.asarray(normals, float)[active]
    selected, ids, b = section_matches(p, edges, cam, target, normals)
    uv, j = project_camera((p[ids] * b[:, :, None]).sum(1), cam)
    n = normals[selected]
    n /= np.linalg.norm(n, axis=1)[:, None]
    # The hit slides along the edge as the endpoints move. Its derivative
    # annihilates the projected edge tangent and maps the scan direction to 1.
    tangent = j @ (p[ids[:, 1]] - p[ids[:, 0]])[:, :, None]
    perpendicular = tangent[:, ::-1, 0] * [-1, 1]
    gradient = perpendicular / (perpendicular * n).sum(1, keepdims=True)
    jac = (gradient[:, None, :] @ j)[:, None] * b[:, :, None, None]
    err = ((uv - target[selected]) * n).sum(1, keepdims=True)
    return np.flatnonzero(active)[selected], ids, jac, err


def view_system(points, faces, observations, contours=(), *, sections=(), cutoff=5.0):
    """Re-linearize landmarks and sliding silhouettes; cutoff is in pixels.

    Observations: (camera, NxK vertex ids, NxK barycentrics, Nx2 pixels, weight).
    Contours: (camera, Nx2 pixels, weight, eligible vertex ids or None).
    Sections: (camera, eligible edges, Nx2 targets, outward normals, weight).
    """
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("invalid robust cutoff")
    p = np.asarray(points, float)
    matrices = []
    rhs = []

    def add(ids, jac, error, weight):
        w = np.broadcast_to(np.asarray(weight, float), (len(error),))
        if not np.isfinite(w).all() or (w < 0).any() or not np.isfinite(error).all():
            raise ValueError("invalid observations")
        robust = np.sqrt(
            w * np.minimum(1, cutoff / np.maximum(1e-12, np.linalg.norm(error, axis=1)))
        )
        matrices.append(_block(ids, jac * robust[:, None, None, None], len(p)))
        rhs.append((-error * robust[:, None]).ravel())

    for observation in observations:
        ids, b, j, err, weight = _landmarks(p, observation)
        add(ids, j[:, None] * b[:, :, None, None], err, weight)
    for cam, target, weight, candidates in contours:
        target, weight, _ = _active_pixels(target, weight)
        if not len(target):
            continue
        err, ids, left, right = sliding_edges(
            p, faces, cam, target, candidates=candidates, boundary=False
        )
        add(ids, np.stack((left, right), axis=1), err, weight)
    for cam, edges, target, normals, weight in sections:
        rows = _section_rows(p, cam, edges, target, normals, weight)
        if rows is None:
            continue
        selected, ids, jac, err = rows
        add(ids, jac, err, np.broadcast_to(weight, (len(target),))[selected])
    if not matrices:
        raise ValueError("missing constraints")
    return sp.vstack(matrices, format="csr"), np.concatenate(rhs)


def _check_rms(p, checks):
    errors = []
    for observation, _ in checks:
        _, _, _, err, w = _landmarks(p, observation)
        if not w.any():
            raise ValueError("check requires visible landmarks")
        errors.append(np.sqrt(np.average((err * err).sum(1), weights=w)))
    return np.asarray(errors)


def _linearize(system, q, index):
    J, b = system(q.copy(), index)
    J = sp.csr_matrix(J)
    b = np.asarray(b, float)
    if (
        b.ndim != 1
        or J.shape != (len(b), q.size)
        or not np.isfinite(b).all()
        or not np.isfinite(J.data).all()
        or not len(b)
    ):
        raise ValueError("invalid linearization")
    return J, b


def fit_graph(
    rest, faces, system, levels, *, initial=None, mobility=None, guard=None, checks=(),
    refinement=None, control_graph=None, objective=None
):
    """system(current, level_index) returns sparse J and desired J dx, in XYZ order.

    The callback must be repeatable and return comparable residuals at a given
    level. Trial positions are remeasured before acceptance.
    Each scale owns independent controls. The ARAP term references the start of
    that scale. The safety guard always references rest. Zero mobility pins
    vertices. No materials, cameras or light parameters enter the unknowns.
    Optional checks are (landmark observation, allowed RMS increase in pixels)
    pairs. Each is relative to the guarded initial mesh across all levels.
    Optional refinement(current, index, level, graph) returns per-vertex
    activity in [0,1]. An empty active set terminates refinement.
    Optional control_graph restricts geodesic weights to allowed surface paths.
    Optional objective prepares stage weights, projects proposals and vetoes
    candidates after mesh repair. None preserves the original callback path.
    All triangles remain in the guard and strain evaluation.
    """
    p, f, edges, g = _graph(rest, faces)
    q = p.copy() if initial is None else np.asarray(initial, float).copy()
    mask = np.ones(len(p)) if mobility is None else np.asarray(mobility, float)
    if (
        mask.shape != (len(p),)
        or not np.isfinite(mask).all()
        or (mask < 0).any()
        or (mask > 1).any()
    ):
        raise ValueError("invalid mobility")
    guard = {} if guard is None else guard
    # _graph stores each edge once, from lower to higher vertex ID. The
    # repair stencil must see both directions, irrespective of mesh ordering.
    adjacency = g + g.T
    if control_graph is not None:
        if control_graph.shape != g.shape:
            raise ValueError("control graph size mismatch")
        g = control_graph
    q, start = _guard(p, f, edges, adjacency, p, q, **guard)
    checks = tuple(checks)
    tolerance = np.asarray([t for _, t in checks], float)
    if tolerance.ndim != 1 or not np.isfinite(tolerance).all() or (tolerance < 0).any():
        raise ValueError("expected nonnegative pixel tolerances")
    baseline = _check_rms(q, checks)
    limits = baseline + tolerance
    i, j = edges.T
    E = sp.csr_matrix(
        (np.tile([1.0, -1.0], len(i)), (np.arange(len(i)).repeat(2), edges.ravel())),
        shape=(len(i), len(p)),
    )
    history = []
    stages = []
    order = np.lexsort(p.T[::-1])
    last = np.inf
    for index, level in enumerate(levels):
        if not (
            0 < level.spacing < last
            and level.rigidity > 0
            and level.damping > 0
            and 0 < level.step <= 1
            and level.iterations >= 1
            and np.isfinite([level.rigidity, level.damping]).all()
        ):
            raise ValueError("expected descending positive graph scales")
        last = level.spacing
        activity = mask
        if refinement is not None:
            scale_mask = np.asarray(refinement(q.copy(), index, level, g),float)
            if (scale_mask.shape != mask.shape or not np.isfinite(scale_mask).all()
                    or np.any((scale_mask<0)|(scale_mask>1))):
                raise ValueError("invalid refinement field")
            activity = mask * scale_mask
            if not activity.any():
                break
        candidates = order if refinement is None else order[activity[order]>0]
        W = sp.diags(activity) @ _weights(g, level.spacing, candidates)
        B = sp.kron(W, sp.eye(3), format="csr")
        if objective is not None:
            objective.prepare(q,index,B)
        d = q[i] - q[j]
        length = np.linalg.norm(d, axis=1)
        w = np.median(length) / length
        L = sp.kron((E @ W).T @ sp.diags(w), sp.eye(3), format="csr") * level.rigidity
        H = sp.kron(
            (E @ W).T @ sp.diags(level.rigidity * w) @ (E @ W), sp.eye(3), format="csc"
        )
        H += sp.eye(B.shape[1], format="csc") * level.damping
        J, b = _linearize(system, q, index)
        for _ in range(level.iterations):
            before = float(np.linalg.norm(b))
            A = J @ B
            R = local_rotations(q, i, j, w, d)
            correction = np.einsum("nij,nj->ni", 0.5 * (R[i] + R[j]), d) - (q[i] - q[j])
            x = spsolve((A.T @ A + H).tocsc(), A.T @ b + L @ correction.ravel())
            if objective is not None:
                x = objective.project(q,x)
            delta = level.step * (B @ x).reshape(-1, 3)
            prev = q
            # Recheck the actual guarded proposal. Local repairs can move
            # neighbouring anchors, and interpolation alone can fold a triangle.
            for power in range(12):
                scale = 0.5**power
                trial, alpha = _guard(
                    p, f, edges, adjacency, prev, prev + scale * delta, **guard
                )
                try:
                    rms = _check_rms(trial, checks)
                    if np.any(rms > limits):
                        continue
                    next_j, next_b = _linearize(system, trial, index)
                except (InvalidDepth, NoVisibleEdge):
                    continue
                # A smaller system can look cheaper simply by losing hits.
                if len(next_b) < len(b) or np.linalg.norm(next_b) > before:
                    continue
                if objective is not None and not objective.accept(trial):
                    continue
                q, J, b = trial, next_j, next_b
                break
            else:
                scale = 0.0
                rms = _check_rms(prev, checks)
            history.append(
                dict(
                    level=index,
                    controls=W.shape[1],
                    limited=int((alpha < 1).sum()) if scale else 0,
                    step_max=float(np.linalg.norm(q - prev, axis=1).max()),
                    residual=before,
                    accepted_residual=float(np.linalg.norm(b)),
                    scale=scale,
                )
            )
            if checks:
                history[-1].update(
                    initial_rms=baseline.tolist(),
                    accepted_rms=rms.tolist(),
                )
            if scale == 0 or np.array_equal(q, prev):
                break
        stages.append(q.copy())
    if not stages and (refinement is None or last == np.inf):
        raise ValueError("empty graph schedule")
    return dict(positions=q, stages=stages, history=history, initial_weights=start)
