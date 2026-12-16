"""Sparse local/global surface fitting with rest-relative local backtracking."""

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve
from .graph import _block, _graph
from .differential import surface_rows
from .projection import InvalidDepth, project_camera
from .sliding import sliding_edges, NoVisibleEdge
from .quality import inspect_surface
from .surface_arap import _indices, local_rotations


def _blocks(ids, blocks, n):
    """Jacobian for one or more scalar observations per selected vertex."""
    return _block(ids[:, None], blocks[:, None], n)


def _violations(check, faces):
    return np.unique(
        np.concatenate(
            [
                np.asarray(check[k], int).ravel()
                for k in ("bad_edges", "bad_triangles", "bad_pairs")
            ]
            + [faces[check.get("bad_stretch_ids", [])].ravel()]
        )
    )


def _clip_step(p, f, q, step, bounds, limit):
    scales = np.ones(len(p))
    for attempt in range(limit + 2):
        candidate = q + step * scales[:, None]
        check = inspect_surface(p, candidate, f, strict=False, **bounds)
        if check["within_bounds"]:
            return candidate, scales, check
        bad = _violations(check, f)
        scales[bad] *= 0.5 if attempt < limit else 0.0
    # A newly frozen boundary can expose a violation in an adjacent face.
    return None


def solve_joint(
    vertices,
    triangles,
    *,
    points=(),
    spheres=(),
    sections=(),
    curvatures=(),
    normals=(),
    views=(),
    pins=(),
    region=None,
    rigidity=1.0,
    bending=0.02,
    rest=1e-5,
    bounds=None,
    surface_guard=None,
    iterations=20,
    backtracks=12,
    tolerance=1e-6,
):
    """Combine weighted XYZ and calibrated image goals. Pins and exterior are exact."""
    p, f, edges, _ = _graph(vertices, triangles)
    n = len(p)
    fixed = _indices(pins, n, "pin")
    active = np.unique(edges) if region is None else _indices(region, n, "region", 1)
    if not np.isin(active, edges).all():
        raise ValueError("Region contains isolated vertices")
    active = np.setdiff1d(active, fixed)
    if not len(active):
        raise ValueError("Empty active region")
    free = (3 * active[:, None] + np.arange(3)).ravel()
    if (
        not np.isfinite([rigidity, bending, rest, tolerance]).all()
        or min(rigidity, bending) < 0
        or min(rest, tolerance) <= 0
    ):
        raise ValueError(
            "Nonnegative regularizers and positive rest/tolerance required"
        )
    if not all(isinstance(v, int) and v > 0 for v in (iterations, backtracks)):
        raise ValueError("Invalid iteration limits")
    bounds = dict(bounds or {})
    if "strict" in bounds:
        raise ValueError("Joint bounds always apply to accepted steps")
    quality = inspect_surface(p, p, f, **bounds)
    i, j = edges.T
    d = p[i] - p[j]
    lengths = np.linalg.norm(d, axis=1)
    unit = np.median(lengths)
    w = unit / lengths
    incidence = sp.coo_matrix(
        (
            np.tile([1.0, -1.0], len(i)),
            (np.repeat(np.arange(len(i)), 2), edges.ravel()),
        ),
        shape=(len(i), n),
    ).tocsr()
    lap = incidence.T @ sp.diags(w) @ incidence

    def lift(a):
        return sp.kron(a, sp.eye(3), format="csr")

    edge_j = lift(sp.diags(np.sqrt(0.5 * rigidity * w)) @ incidence)
    smooth = lift(sp.vstack([np.sqrt(bending) * lap, np.sqrt(rest) * sp.eye(n)]))
    points = list(points)
    views = list(views)
    spheres = list(spheres)
    local_goals = [
        (kind, list(group))
        for kind, group in (
            ("sections", sections),
            ("curvatures", curvatures),
            ("normals", normals),
        )
    ]
    if (
        not points
        and not views
        and not spheres
        and not any(group for _, group in local_goals)
    ):
        raise ValueError("Provide at least one goal")

    def evaluate(q, derive=False):
        errors = []
        matrices = []
        metrics = {}

        def add(label, residual, weight, jacobian):
            err = np.asarray(residual, float)
            if (
                not err.size
                or not np.isfinite(err).all()
                or not np.isfinite(weight)
                or weight <= 0
            ):
                raise ValueError("Invalid goal or weight")
            metrics[label] = float(np.sqrt(np.mean(np.sum(err**2, axis=1))))
            errors.append(err.ravel() * np.sqrt(weight))
            if derive:
                matrices.append(jacobian * np.sqrt(weight))

        for kind, group in local_goals:
            for k, (rows, goal, weight) in enumerate(group):
                residual, J = surface_rows(q, kind, rows, goal, derive)
                add(f"{kind}{k}", residual, weight, J)
        for k, (indices, xyz, weight) in enumerate(points):
            ids = _indices(indices, n, "point", 1)
            if np.shape(xyz) != (len(ids), 3):
                raise ValueError("Expected Nx3 goals")
            add(
                f"xyz{k}",
                q[ids] - xyz,
                weight,
                _blocks(ids, np.broadcast_to(np.eye(3), (len(ids), 3, 3)), n)
                if derive
                else None,
            )
        for k, (indices, center, radius, weight) in enumerate(spheres):
            ids = _indices(indices, n, "sphere", 1)
            center = np.asarray(center, float)
            radius = np.broadcast_to(np.asarray(radius, float), (len(ids),))
            if center.shape != (3,) or np.any(radius <= 0):
                raise ValueError("Expected sphere center and positive radii")
            delta = q[ids] - center
            distance = np.linalg.norm(delta, axis=1)
            if np.any(distance == 0):
                raise ValueError("Undefined normal at sphere center")
            add(
                f"sphere{k}",
                (distance - radius)[:, None],
                weight,
                _blocks(ids, (delta / distance[:, None])[:, None, :], n)
                if derive
                else None,
            )
        for k, view in enumerate(views):
            camera = view["camera"]
            weight = view.get("weight", 1.0)
            if not any(
                key in view
                for key in ("landmarks", "outline", "curve", "sliding", "directional")
            ):
                raise ValueError("Empty view")
            if "directional" in view:
                ids, direction, goal = view["directional"]
                ids = _indices(ids, n, "directional", 1)
                uv, jac = project_camera(q[ids], camera)
                direction = np.broadcast_to(np.asarray(direction, float), uv.shape)
                length = np.linalg.norm(direction, axis=1)
                if np.any(length < 1e-12) or np.shape(goal) != (len(ids),):
                    raise ValueError("invalid directional goal")
                direction = direction / length[:, None]
                add(
                    f"directional{k}",
                    ((uv * direction).sum(1) - goal)[:, None],
                    weight,
                    _blocks(ids, (direction[:, None, :] @ jac), n) if derive else None,
                )
            if "landmarks" in view:
                ids, goal = view["landmarks"]
                ids = _indices(ids, n, "landmark", 1)
                uv, jac = project_camera(q[ids], camera)
                if np.shape(goal) != uv.shape:
                    raise ValueError("Expected Nx2 goals")
                add(
                    f"pixels{k}",
                    uv - goal,
                    weight,
                    _blocks(ids, jac, n) if derive else None,
                )
            if "curve" in view:
                ids, curve = view["curve"]
                ids = _indices(ids, n, "curve", 1)
                uv, jac = project_camera(q[ids], camera)
                line = np.asarray(curve, float)
                if line.ndim != 2 or line.shape[1] != 2 or len(line) < 2:
                    raise ValueError("Expected an open Nx2 polyline")
                edges2 = np.diff(line, axis=0)
                length2 = np.sum(edges2**2, axis=1)
                if np.any(length2 == 0) or not np.isfinite(line).all():
                    raise ValueError("Invalid curve segment")
                offset = uv[:, None] - line[:-1]
                t = np.sum(offset * edges2, axis=2) / length2
                diff = offset - np.clip(t, 0, 1)[:, :, None] * edges2
                chosen = np.argmin(np.sum(diff**2, axis=2), axis=1)
                rows = np.arange(len(ids))
                param = t[rows, chosen]
                tangent = edges2[chosen] / np.sqrt(length2[chosen, None])
                tangent[(param <= 0) | (param >= 1)] = 0
                normal = np.eye(2) - tangent[:, :, None] * tangent[:, None, :]
                add(
                    f"curve{k}",
                    diff[rows, chosen],
                    weight,
                    _blocks(ids, normal @ jac, n) if derive else None,
                )
            if "sliding" in view:
                pool = (
                    _indices(view["candidates"], n, "sliding", 1)
                    if "candidates" in view
                    else None
                )
                err, pair, a0, a1 = sliding_edges(
                    q,
                    f,
                    camera,
                    view["sliding"],
                    candidates=pool,
                    boundary=view.get("boundary", True),
                )
                if "max_distance" in view:
                    limit = float(view["max_distance"])
                    if not np.isfinite(limit) or limit <= 0:
                        raise ValueError("expected a positive pixel distance")
                    distances = np.linalg.norm(err, axis=1)
                    far = distances > limit
                    # Truncated squared loss keeps the row count and cost continuous.
                    err[far] *= limit / distances[far, None]
                    a0[far] = 0
                    a1[far] = 0
                add(
                    f"sliding{k}",
                    err,
                    weight,
                    _blocks(pair[:, 0], a0, n) + _blocks(pair[:, 1], a1, n)
                    if derive
                    else None,
                )
            if "outline" in view:
                pool = _indices(view.get("candidates", np.arange(n)), n, "outline", 1)
                contour = np.asarray(view["outline"], float)
                if contour.ndim != 2 or contour.shape[1] != 2 or not len(contour):
                    raise ValueError("Expected Nx2 outline")
                uv, jac = project_camera(q[pool], camera)
                angles = np.arange(48) * np.pi / 24
                normals = np.stack([np.cos(angles), np.sin(angles)], axis=1)
                h = uv @ normals.T
                chosen = h.argmax(0)
                residual = h.max(0) - (contour @ normals.T).max(0)
                blocks = np.einsum("ij,ijk->ik", normals, jac[chosen])[:, None, :]
                add(
                    f"outline{k}",
                    residual[:, None],
                    weight,
                    _blocks(pool[chosen], blocks, n) if derive else None,
                )
        errors.append(smooth @ (q - p).ravel())
        if derive:
            matrices.append(smooth)
        if rigidity:
            rotations = local_rotations(q, i, j, w, d)
            for end in (i, j):
                diff = q[i] - q[j] - np.einsum("ijk,ik->ij", rotations[end], d)
                errors.append((np.sqrt(0.5 * rigidity * w)[:, None] * diff).ravel())
                if derive:
                    matrices.append(edge_j)
        r = np.concatenate(errors)
        return (
            float(r @ r),
            metrics,
            r,
            sp.vstack(matrices, format="csr")[:, free] if derive else None,
        )

    q = p.copy()
    loss, initial, _, _ = evaluate(q)
    history = [loss]
    accepted_scales = []
    rejected = 0
    limited = set()
    status = "iteration_limit"
    metrics = initial
    for _ in range(iterations):
        _, _, r, J = evaluate(q, True)
        step = np.zeros_like(q)
        step.ravel()[free] = spsolve((J.T @ J).tocsc(), -J.T @ r)
        if not np.isfinite(step).all():
            raise ArithmeticError("Invalid joint step")
        if np.linalg.norm(step, axis=1).max() <= unit * tolerance:
            status = "stationary"
            break
        for power in range(backtracks + 1):
            trial = _clip_step(p, f, q, step * (0.5**power), bounds, backtracks)
            if trial is None:
                continue
            candidate, scales, check = trial
            try:
                value, observed, _, _ = evaluate(candidate)
            except (NoVisibleEdge, InvalidDepth):
                continue
            if value < loss:
                if surface_guard is not None and not surface_guard(candidate.copy()):
                    rejected += 1
                    continue
                limited.update(
                    np.flatnonzero((scales < 1) & np.any(step != 0, axis=1)).tolist()
                )
                q, loss, metrics, quality = candidate, value, observed, check
                history.append(loss)
                accepted_scales.append(0.5**power)
                break
        else:
            status = "stalled"
            break
    return dict(
        positions=q,
        active=active,
        quality=quality,
        report=dict(
            status=status,
            loss=history,
            global_step_scales=accepted_scales,
            surface_rejections=rejected,
            initial_rms=initial,
            final_rms=metrics,
            limited_vertices=sorted(limited),
        ),
    )
