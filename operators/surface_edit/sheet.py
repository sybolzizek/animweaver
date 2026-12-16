"""Joint multiview surface fitting and frequency-limited transfer in world units."""

from dataclasses import dataclass
from itertools import combinations
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve, cg, splu, LinearOperator

from .depth_fusion import calibrate_depths, patch_stereo
from .graph import _graph, _block
from .graph_fit import _guard, _section_rows
from .profile_features import ProfileFeatures, profile_rows
from .observations import _unit, topology, geometry_signature
from .internal_curves import InternalCurve, curve_system
from .curve_sections import CurveSections
from .projection import project_camera
from .quality import inspect_surface
from .reconstruction import (
    SurfaceTarget,
    _integrate,
    _planes,
    _rays,
    _sample,
    transfer_detail_error,
)
from .relief import _frame, _normalize
from .surface_arap import _indices
from .surface_frequency import _cotangent, split_residual
from .triangle_feedback import raster


@dataclass(frozen=True)
class Outline:
    """Visible image sections. Directions point outwards. Zero weight excludes a row."""

    camera: np.ndarray
    pixels: np.ndarray
    directions: np.ndarray
    weights: object = 1.0
    eligible: object = None
    features: ProfileFeatures | None = None

    @classmethod
    def from_mask(
        cls,
        camera,
        mask,
        rows,
        *,
        side,
        weights=1.0,
        eligible=None,
        features=None,
        pixel_edges=False,
    ):
        """Use outer left/right crossings only on supplied visible scanlines."""
        a = np.asarray(mask)
        y = np.asarray(rows)
        if (
            a.ndim != 2
            or a.dtype != bool
            or y.ndim != 1
            or not len(y)
            or y.dtype.kind not in "iu"
            or y.min() < 0
            or y.max() >= len(a)
            or (y[1:] <= y[:-1]).any()
            or side not in ("left", "right")
        ):
            raise ValueError(
                "expected a binary mask, increasing rows and left/right side"
            )
        s = a[y]
        sign = 1 if side == "right" else -1
        x = s.argmax(1) if sign < 0 else s.shape[1] - 1 - s[:, ::-1].argmax(1)
        valid = s.any(1) & (x > 0) & (x < s.shape[1] - 1)
        return cls(
            camera,
            np.column_stack((x + 0.5 * sign if pixel_edges else x, y)),
            np.tile([sign, 0.0], (len(x), 1)),
            _unit(weights, (len(x),)) * valid,
            eligible,
            features,
        )


def _normals(p, f):
    a, b, c = p[f].transpose(1, 0, 2)
    n = np.zeros_like(p)
    np.add.at(n, f.ravel(), np.repeat(np.cross(b - a, c - a), 3, axis=0))
    return _normalize(n)


def _schedule(scales):
    s = np.asarray(scales, float)
    if (
        s.ndim != 1
        or not len(s)
        or not np.isfinite(s).all()
        or s.min() <= 0
        or (np.diff(s) >= 0).any()
    ):
        raise ValueError("expected descending positive world-space scales")
    return s


def _sections(outlines, edges, subset, count):
    rows = []
    for curve in outlines:
        xy = np.asarray(curve.pixels, float)
        w = _unit(curve.weights, (len(xy),))
        if not w.any():
            continue
        selected = edges
        if curve.eligible is not None:
            allowed = np.asarray(curve.eligible)
            if allowed.shape != (count,) or allowed.dtype != bool:
                raise ValueError("expected one boolean eligibility flag per vertex")
            selected = edges[allowed[subset][edges].all(1)]
        if not len(selected):
            raise ValueError("empty outline patch")
        rows.append(
            (
                np.asarray(curve.camera, float),
                selected,
                xy,
                curve.directions,
                w,
                curve.features,
            )
        )
    return rows


def _outline_system(p, sections, B, strength, trace):
    """Reselect outermost perspective-correct crossings at every step."""
    blocks = []
    errors = []
    for section in sections:
        camera, edges, xy, directions, w, features = section
        _, jac = project_camera(p[np.unique(edges)], camera)
        pitch = 1 / np.median(np.linalg.norm(jac, axis=2))
        step = (
            np.median(np.linalg.norm(np.diff(xy[w > 0], axis=0), axis=1))
            if (w > 0).sum() > 1
            else 1.0
        )
        ids, pair, J, residual = _section_rows(p, camera, edges, xy, directions, w)
        M = _block(pair, J, len(p))
        # Keep the sliding derivative unweighted until after composing each
        # feature. Treating the robust weights as heights invents curvature.
        factor = np.sqrt(strength * max(step, 1.0) * pitch) * pitch

        def add(A, err, weight, name):
            robust = np.sqrt(
                weight * np.minimum(1.0, 8.0 / np.maximum(1e-12, abs(err)))
            )
            mat = sparse.diags(robust) @ A
            cap = np.maximum(
                1.0, pitch * np.sqrt(mat.multiply(mat).sum(axis=1).A1) / 2.0
            )
            blocks.append(sparse.diags(factor / cap) @ mat @ B)
            errors.append(-err * robust * factor / cap)
            trace[name] = trace.get(name, 0) + len(err)

        add(M, residual[:, 0], w[ids], "outline_rows")
        if features is not None:
            for R, err, weight, kind in profile_rows(
                xy, directions, ids, residual[:, 0], w, features
            ):
                add(R @ M, err, weight, kind + "_rows")
    return sparse.vstack(blocks, format="csr"), np.concatenate(errors)


def _basis(directions):
    return sparse.csr_matrix(
        (
            directions.ravel(),
            (np.arange(directions.size), np.arange(len(directions)).repeat(3)),
        ),
        shape=(directions.size, len(directions)),
    )


def _motion(x, axis):
    return x.reshape(-1, 3) if axis is None else axis * x[:, None]


def _solve_xyz(A, b):
    # The three diagonal blocks share a biharmonic regularizer. Factor their
    # mean once, applying its inverse independently to XYZ during coupled CG.
    block = sum(A[k::3, k::3] for k in range(3)) / 3
    lu = splu(block.tocsc())
    M = LinearOperator(
        A.shape, matvec=lambda r: lu.solve(r.reshape(-1, 3)).ravel(), dtype=float
    )
    sol, status = cg(A, b, M=M, rtol=1e-7, maxiter=300)
    if status:
        raise ArithmeticError("coupled XYZ deformation failed to converge")
    return sol


def _local_step(p, f, axis, x, goal, lhs, rhs, min_dot, trace):
    """Per-vertex backtracking along the allowed axes, with a full mesh recheck."""
    _, _, edges, adjacency = _graph(p, f)
    current = p + _motion(x, axis)
    delta = 0.78 * (goal - x)
    _, alpha = _guard(
        p,
        f,
        edges,
        adjacency + adjacency.T,
        current,
        current + _motion(delta, axis),
        area=0.20,
        stretch=(0.35, 2.5),
        min_normal_dot=min_dot,
        projected_area=False,
    )
    step = (alpha.repeat(3) if axis is None else alpha) * delta
    # Varying step sizes can increase bending energy at patch boundaries.
    # The quadratic provides an exact descent test for this linearization.
    slope = float(step @ rhs)
    curvature = float(step @ (lhs @ step))
    if slope <= 0 or curvature <= 0:
        return None
    gain = min(1.0, slope / curvature)
    if gain < 0.01:
        return None
    result = x + gain * step
    trial = p + _motion(result, axis)
    if not inspect_surface(p, trial, f, strict=False, min_normal_dot=min_dot)[
        "within_bounds"
    ]:
        return None
    if trace is not None:
        active = np.any(_motion(delta, axis) != 0, axis=1)
        trace.update(
            local_limited=int(((alpha < 1) & active).sum()),
            local_gain=gain,
            local_full=int(((alpha == 1) & active).sum()),
        )
    return result, trial


def _safe_update(
    p, f, axis, x, lhs, rhs, free, bounds, min_dot, *, trace=None, local_steps=True
):
    """Keep a small strained rim fixed and redistribute its update by re-solving."""
    movable = free
    for attempt in range(5):
        direction = np.zeros_like(x)
        if axis is None:
            ids = (3 * movable[:, None] + np.arange(3)).ravel()
            direction[ids] = _solve_xyz(lhs[ids][:, ids], rhs[ids])
        else:
            direction[movable] = spsolve(lhs[movable][:, movable], rhs[movable])
        if not np.isfinite(direction).all():
            raise ArithmeticError("unstable surface solve")
        if axis is None:
            v = (x + direction).reshape(-1, 3)
            factor = np.minimum(
                1.0, bounds / np.maximum(np.linalg.norm(v, axis=1), 1e-20)
            )
            goal = x.copy()
            goal[ids] = (v * factor[:, None]).ravel()[ids]
        else:
            goal = np.clip(x + direction, -bounds, bounds)
        if trace is not None and attempt == 0:
            trace["requested_step"] = float(
                np.linalg.norm(_motion(goal - x, axis), axis=1).max()
            )
        for power in range(14):
            proposal = x + (0.78 * 0.5**power) * (goal - x)
            trial = p + _motion(proposal, axis)
            quality = inspect_surface(p, trial, f, strict=False, min_normal_dot=min_dot)
            if trace is not None and attempt == power == 0:
                trace["initial_bad_faces"] = len(quality["bad_triangles"])
                trace["initial_bad_edges"] = len(quality["bad_edges"])
            if quality["within_bounds"]:
                return proposal, trial, len(free) - len(movable), power
            if power == 1:
                # A tiny triangle at the angular limit must not freeze a
                # disconnected region or create a hard post-solve clamp.
                bad = np.unique(
                    np.concatenate(
                        [
                            np.asarray(quality[k], int).ravel()
                            for k in ("bad_triangles", "bad_edges")
                        ]
                    )
                )
                keep = np.setdiff1d(movable, bad, assume_unique=True)
                if attempt < 4 and len(movable) > len(keep) >= 0.95 * len(free):
                    movable = keep
                    break
                if local_steps:
                    local = _local_step(p, f, axis, x, goal, lhs, rhs, min_dot, trace)
                    if local is not None:
                        return *local, len(free) - len(movable), 0
        else:
            return None


def _solve(
    p,
    f,
    edges,
    axis,
    mobility,
    scales,
    iterations,
    observe,
    sections,
    strength,
    limit,
    min_dot,
    local_steps=True,
    vector_motion=False,
    detail_trust=None,
    internal_curves=(),
    curve_strength=0.15,
    curve_sections=None,
    section_strength=4.0,
):
    if (
        not isinstance(iterations, int)
        or iterations < 1
        or not np.isfinite([strength, limit, min_dot]).all()
        or strength <= 0
        or limit <= 0
        or not 0 <= min_dot < 1
        or not np.isfinite(axis).all()
        or axis.shape != p.shape
        or (np.linalg.norm(axis, axis=1) < 1e-8).any()
    ):
        raise ValueError("invalid solver controls or deformation axis")
    axis = _normalize(axis)
    B = sparse.eye(p.size, format="csr") if vector_motion else _basis(axis)
    mass, L, valid = _cotangent(p, f)
    if not valid.all():
        raise ValueError("degenerate patch")
    inv = sparse.diags(1 / np.maximum(mass, 1e-20))
    bend = L.T @ inv @ L
    fixed = mobility == 0
    free = np.flatnonzero(~fixed)
    if not len(free):
        raise ValueError("empty editable patch")
    ridge = sparse.diags(
        mass * (0.022 + ((1 - mobility) / np.maximum(mobility, 0.025)) ** 2)
    )
    x = np.zeros(B.shape[1])
    cur = p.copy()
    stages = []
    history = []
    for scale in _schedule(scales):
        smooth = scale**4 * bend + 0.35 * scale**2 * L
        if detail_trust is not None:
            # Careful with spatially varying weights: keep the form PSD.
            # Only the displacement is penalized. Never diffuse rest features.
            floor = 0.60 * scales[0]
            extra = max(0.0, floor**4 - scale**4) * (1.0 - detail_trust) ** 2
            smooth += L.T @ sparse.diags(extra) @ inv @ L
        # Regularize the total displacement, so a finer level cannot accumulate
        # independent high-frequency increments from previous outer passes.
        H = smooth + ridge
        if vector_motion:
            H = sparse.kron(H, sparse.eye(3), format="csr")
        for _ in range(iterations):
            A, b, coverage = observe(cur, axis, mass, edges, scale)
            trace = {}
            if sections:
                C, y = _outline_system(cur, sections, B, strength, trace)
                A = sparse.vstack((A, C), format="csr")
                b = np.r_[b, y]
            if internal_curves:
                system = curve_system(cur, internal_curves, B, curve_strength, trace)
                if system is not None:
                    C, y = system
                    A = sparse.vstack((A, C), format="csr")
                    b = np.r_[b, y]
            if curve_sections is not None and np.any(curve_sections.confidence > 0):
                C, y = curve_sections.system(p, cur, scale, section_strength)
                A = sparse.vstack((A, C @ B), format="csr")
                b = np.r_[b, y]
                trace["section_samples"] = len(y) // 3
            lhs = (H + A.T @ A).tocsc()
            update = _safe_update(
                p,
                f,
                None if vector_motion else axis,
                x,
                lhs,
                A.T @ b - H @ x,
                free,
                limit * mobility,
                min_dot,
                trace=trace,
                local_steps=local_steps,
            )
            if update is None:
                history.append(
                    dict(scale=float(scale), step=0.0, status="guard_stalled", **trace)
                )
                break
            proposal, trial, limited, backtracks = update
            step = float(np.linalg.norm(trial - cur, axis=1).max())
            x = proposal
            cur = trial
            history.append(
                dict(
                    scale=float(scale),
                    step=step,
                    observed=int((coverage > 0).sum()),
                    isolated=limited,
                    backtracks=backtracks,
                    **trace,
                )
            )
            if step < scale * 1e-4:
                break
        stages.append(cur.copy())
    return cur, stages, history


def _project_grid(p, f, grid, stride, tolerance):
    camera, d, w, _, normals = grid
    uv, _ = project_camera(p, camera)
    xy = uv / stride
    conf = _sample(w, xy)
    measured = _sample(w * d, xy) / np.maximum(conf, 1e-10)
    n = _normalize(
        np.column_stack(
            [_sample(channel * w, xy) for channel in normals.transpose(2, 0, 1)]
        )
    )
    _, ray = _rays(camera, uv)
    depth = p @ _frame(camera)[2]
    gap = measured - depth
    incidence = -(n * _normalize(ray)).sum(1)
    # Reject self-occlusion against this iteration's actual surface, before
    # applying target confidence. A hidden vertex cannot borrow an outer hit.
    pixels, idx, bary = raster(
        p, f, camera, tuple(np.array(w.shape) * stride), stride=stride
    )
    front = np.full(w.shape, np.inf)
    front[tuple((pixels // stride).T[::-1])] = (bary * depth[f[idx]]).sum(1)
    coords = np.rint(xy).astype(int).clip(0, np.array(w.shape[::-1]) - 1)
    visible = depth <= front[tuple(coords.T[::-1])] + tolerance * 0.2
    confidence = (
        conf
        * visible
        * np.clip((incidence - 0.1) / 0.45, 0, 1)
        / (1 + (gap / tolerance) ** 2)
    )
    return n, (n * ray).sum(1) * gap, confidence


def _filter_motion(p, f, cur, scale, limit, axes):
    """Filter only the deformation. Clip travel and re-check actual triangles."""
    band = split_residual(p, f, cur - p, scale=scale)
    delta = band["coarse"]
    if axes is not None:
        unit = _normalize(axes)
        delta = unit * (delta * unit).sum(1, keepdims=True)
    length = np.linalg.norm(delta, axis=1, keepdims=True)
    delta *= np.minimum(1.0, limit / np.maximum(length, 1e-12))
    _, _, edges, g = _graph(p, f)
    q, alpha = _guard(
        p,
        f,
        edges,
        g + g.T,
        p,
        p + delta,
        area=0.20,
        stretch=(0.35, 2.5),
        min_normal_dot=0.15,
        projected_area=False,
    )
    inspect_surface(p, q, f, min_normal_dot=0.15)
    return q, dict(
        scale=float(scale),
        fine_rms=band["report"]["fine_rms"],
        limited=int((alpha < 1).sum()),
        max_step=float(np.linalg.norm(q - p, axis=1).max()),
    )


def reconstruct_sheet(
    registration,
    vertices,
    faces,
    scales,
    *,
    outlines=(),
    axes=None,
    stride=3,
    screen=0.1,
    pixel_sigma=3.0,
    tolerance,
    limit,
    iterations=3,
    outline_strength=0.2,
    normal_length=None,
    fusion=None,
    images=None,
    local_steps=None,
    motion_scale=None,
    consensus=False,
    vector_motion=False,
    adaptive_detail=False,
    internal_curves=(),
    curve_strength=0.15,
    curve_sections=None,
    section_strength=4.0,
):
    """Reconstruct a single sheet on a supplied coarse domain, e.g. a cylindrical grid.

    Each degree of freedom is shared by all visible cameras. The domain must
    cover the intended surface with outward winding. Unseen spans are inferred
    by regularization and have zero measured support.
    Supply registered grayscale byte images for patch stereo. Set fusion=True
    for robust calibration without images. With no images the default retains
    the metric depth path. Local steps default to on for fusion only.
    Pass the values from track_internal_curves as internal_curves. Their
    source geometry and triangle ordering must match the supplied domain.
    Optional curve_sections supplies independently tracked cross-stroke
    samples. Their profiles are reconstructed at each physical scale.
    consensus caps shared camera votes and rejects incompatible peaks.
    vector_motion solves in XYZ with coupled plane and normal observations.
    adaptive_detail strengthens bending regularization where fine structure
    lacks reliable stereo coverage. Neither option changes the rest mesh.
    motion_scale optionally filters the final displacement field in mesh units.
    Explicit axes are respected. Without explicit axes the post-filter allows
    coherent vector motion across sharp changes of the surface normal.
    """
    p, f, edges, _ = _graph(vertices, faces)
    if (
        not isinstance(stride, int)
        or stride < 1
        or not np.isfinite([screen, tolerance, pixel_sigma]).all()
        or min(screen, tolerance, pixel_sigma) <= 0
        or len(registration["views"]) < 2
    ):
        raise ValueError(
            "expected at least two registered maps and positive parameters"
        )
    internal_curves = tuple(internal_curves)
    if curve_sections is not None:
        if (
            not isinstance(curve_sections, CurveSections)
            or not np.isfinite(section_strength)
            or section_strength <= 0
        ):
            raise ValueError("expected tracked sections and positive strength")
        curve_sections.validate(p, f)
    if not np.isfinite(curve_strength) or curve_strength <= 0:
        raise ValueError("expected positive curve strength")
    if internal_curves:
        tag = topology(len(p), f)
        sig = geometry_signature(p)
        if any(
            not isinstance(c, InternalCurve) or c.topology != tag or c.geometry != sig
            for c in internal_curves
        ):
            raise ValueError("internal curves require the original source geometry")
    if vector_motion and axes is not None:
        raise ValueError("vector motion cannot override constrained axes")
    if adaptive_detail and images is None:
        raise ValueError("adaptive detail requires stereo evidence")
    if consensus and images is None:
        raise ValueError("stereo consensus requires images")
    if fusion is None:
        fusion = images is not None
    if local_steps is None:
        local_steps = fusion
    if images is not None and not fusion:
        raise ValueError("stereo images require fusion")
    axis = _normals(p, f) if axes is None else np.asarray(axes, float)
    if fusion:
        registration = calibrate_depths(
            registration, tolerance=tolerance, pixel_sigma=pixel_sigma
        )
        if axes is None:
            axis = split_residual(p, f, axis, scale=_schedule(scales)[0] * 0.5)[
                "coarse"
            ]
        if (
            axis.shape != p.shape
            or not np.isfinite(axis).all()
            or (np.linalg.norm(axis, axis=1) < 1e-8).any()
        ):
            raise ValueError("invalid displacement axis")
        axis = _normalize(axis)
    centers = [np.linalg.svd(v.camera)[2][-1] for v in registration["views"].values()]
    if any(abs(a @ b) > 1 - 1e-10 for a, b in combinations(centers, 2)):
        raise ValueError("duplicate camera center")
    sections = _sections(outlines, edges, np.arange(len(p)), len(p))
    grids = [
        _integrate(
            v,
            registration["tracks"][k],
            registration["points"],
            stride,
            screen,
            pixel_sigma,
        )
        for k, v in registration["views"].items()
    ]
    if normal_length is None:
        normal_length = 2 * np.median(
            np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1)
        )
    if not np.isfinite(normal_length) or normal_length < 0:
        raise ValueError("invalid normal length")

    stereo = np.zeros(len(p))
    confidence_rgb = np.zeros(len(p))
    rgb_views = {}
    keys = list(registration["views"])
    if images is not None:
        visibility = {
            k: _project_grid(p, f, grid, stride, tolerance)[2] > 0
            for k, grid in zip(keys, grids)
        }
        stereo, confidence_rgb, rgb_views = patch_stereo(
            p,
            axis,
            registration["views"],
            images,
            visibility,
            limit=limit,
            consensus=consensus,
        )

    detail_trust = None
    if adaptive_detail:
        count = sum(mask.astype(int) for mask in rgb_views.values())
        detail_trust = np.sqrt(confidence_rgb) * np.minimum(count / 3.0, 1.0)

    def readings(cur):
        planes = []
        geom = _normals(cur, f)
        for grid in grids:
            n, h, w = _project_grid(cur, f, grid, stride, tolerance)
            w *= np.clip((np.sum(n * geom, 1) - 0.12) / 0.6, 0, 1)
            planes.append((n, h, w))
        if not fusion:
            yield from planes
            return
        # Compare the measured planes in a common displacement coordinate.
        # Foreshortened views cannot vote against a well aligned view.
        dot = np.array([(axis * n).sum(1) for n, _, _ in planes])
        offsets = np.array([h for _, h, _ in planes]) / np.maximum(dot, 0.2)
        weight = np.array([w for _, _, w in planes]) * np.clip((dot - 0.2) / 0.5, 0, 1)
        noise = tolerance * 0.5
        along = ((cur - p) * axis).sum(1)
        for i, (n, h, _) in enumerate(planes):
            others = weight.copy()
            others[i] = 0
            agreement = (others / (1 + ((offsets - offsets[i]) / noise) ** 2)).sum(0)
            trust = (agreement + 0.1) / (others.sum(0) + 0.4)
            trust /= 1 + ((offsets[i] + along - stereo) / noise) ** 2 * confidence_rgb
            # Cauchy confidence on distances to suppress isolated depth spikes.
            trust /= 1 + (offsets[i] / noise) ** 2
            # Repeated depth-model errors across images are correlated. Do not
            # count weak priors as independent full-strength observations.
            trust /= 1 + 8 * confidence_rgb
            yield n, h, weight[i] * trust

    def observe(cur, axis, mass, edges, scale):
        i, j = edges.T
        delta = cur[j] - cur[i]
        length = np.maximum(np.linalg.norm(delta, axis=1), 1e-12)
        matrices = []
        errors = []
        coverage = np.zeros(len(cur))
        if images is not None:
            residual = stereo - ((cur - p) * axis).sum(1)
            strength = confidence_rgb / np.hypot(1, residual / scale)
            factor = np.sqrt(4 * mass * strength)
            matrices.append(
                _basis(axis * factor[:, None]).T
                if vector_motion
                else sparse.diags(factor)
            )
            errors.append(factor * residual)
            coverage += strength
        for n, h, w in readings(cur):
            coverage += w
            if fusion:
                # Keep measurement confidence separate from precision in the solve.
                # A depth prior is noisier than a triangulated texture match.
                w = w / (1 + (tolerance / scale) ** 2)
            weight = np.sqrt(mass * w)
            matrices.append(
                _basis(n * weight[:, None]).T
                if vector_motion
                else sparse.diags(weight * (axis * n).sum(1))
            )
            errors.append(weight * h)
            # Integrate the normal field directly across adjacent shared samples.
            tangent = _normalize(n[i] + n[j])
            pair = np.sqrt(np.minimum(w[i], w[j]) * (mass[i] + mass[j]) / 6)
            pair *= normal_length / length
            if vector_motion:
                vals = np.column_stack((-tangent, tangent))
                columns = (3 * edges[:, :, None] + np.arange(3)).reshape(len(edges), 6)
            else:
                vals = np.column_stack(
                    (-(axis[i] * tangent).sum(1), (axis[j] * tangent).sum(1))
                )
                columns = edges
            matrices.append(
                sparse.csr_matrix(
                    (
                        (vals * pair[:, None]).ravel(),
                        columns.ravel(),
                        columns.shape[1] * np.arange(len(i) + 1),
                    ),
                    shape=(len(i), cur.size if vector_motion else len(cur)),
                )
            )
            errors.append(-pair * (tangent * delta).sum(1))
        if not (coverage > 0).any():
            raise ValueError("no visible overlap with the domain")
        return sparse.vstack(matrices, format="csr"), np.concatenate(errors), coverage

    cur, _, history = _solve(
        p,
        f,
        edges,
        axis,
        np.ones(len(p)),
        scales,
        iterations,
        observe,
        sections,
        outline_strength,
        limit,
        0.15,
        local_steps=local_steps,
        vector_motion=vector_motion,
        detail_trust=detail_trust,
        internal_curves=internal_curves,
        curve_strength=curve_strength,
        curve_sections=curve_sections,
        section_strength=section_strength,
    )
    if motion_scale is not None:
        cur, filter_report = _filter_motion(p, f, cur, motion_scale, limit, axes)
    data = list(readings(cur))
    confidence = np.clip(sum(w for _, _, w in data), 0, 1)
    support = sum(
        ((w > 0.04) & (abs(h) < 0.6 * tolerance)).astype(int) for _, h, w in data
    )
    if images is not None:
        agrees = abs(stereo - ((cur - p) * axis).sum(1)) < min(
            tolerance * 0.5, limit * 0.35
        )
        confidence = np.maximum(confidence, confidence_rgb * agrees)
        support = sum(
            ((w > 0.04) & (abs(h) < 0.6 * tolerance) | (rgb_views[k] & agrees)).astype(
                int
            )
            for k, (_, h, w) in zip(keys, data)
        )
    target = SurfaceTarget(
        cur,
        f.copy(),
        _normals(cur, f),
        confidence,
        support,
        tuple(g[0].copy() for g in grids),
    )
    result = dict(target=target, history=history)
    if vector_motion:
        travel = cur - p
        unit = _normalize(axis)
        tangent = travel - unit * (unit * travel).sum(1, keepdims=True)
        result["tangential_peak"] = float(np.linalg.norm(tangent, axis=1).max())
    if detail_trust is not None:
        result["detail_trust"] = detail_trust
    if motion_scale is not None:
        result["motion_filter"] = filter_report
    if fusion:
        rest_n = _normals(p, f)
        dot = np.clip((rest_n * target.normals).sum(1), -1, 1)
        tilt = np.degrees(np.arccos(dot))
        result["fusion"] = dict(
            normal_change_deg_p95=float(np.percentile(tilt, 95)),
            normal_change_deg_median=float(np.median(tilt)),
            calibration=registration["calibration"],
            stereo_vertices=int((confidence_rgb > 0.05).sum()),
            supported_vertices=int((support >= 2).sum()),
        )
    return result


def transfer_multiscale(
    vertices,
    faces,
    target,
    scales,
    *,
    regions,
    limit,
    radius,
    outlines=(),
    pins=(),
    min_views=2,
    min_cos=0.6,
    iterations=2,
    outline_strength=0.2,
    detail_guard=None,
    local_steps=False,
):
    """Refit at decreasing physical wavelengths and correspondence radii.

    Regions delimit the editable area. Only measured planes and observed
    sections drive the fit. Unsupported points inside can move by continuity.
    """
    p = np.asarray(vertices, float)
    f = np.asarray(faces)
    topology(len(p), f)
    s = _schedule(scales)
    if not regions or not np.isfinite(radius) or radius <= 0:
        raise ValueError("expected positive search radius and region masks")
    mobility = np.maximum.reduce([_unit(w, (len(p),)) for w in regions.values()])
    mobility[_indices(pins, len(p), "pin")] = 0
    patch = f[(mobility[f] > 0).any(1)]
    subset, idx = np.unique(patch, return_inverse=True)
    v, t, edges, _ = _graph(p[subset], idx.reshape(-1, 3))
    sections = _sections(outlines, edges, subset, len(p))
    mask = mobility[subset]
    # Smooth only displacement directions, never the source vertex positions.
    axis = split_residual(v, t, _normals(v, t), scale=s[0] * 0.5)["coarse"]
    coverage = np.zeros(len(p))

    def observe(cur, axis, mass, edges, scale):
        reach = radius * (0.5 + 0.5 * scale / s[0])
        h, n, w = _planes(cur, t, target, {"active": mask}, reach, min_views, min_cos)
        coverage[subset] = np.maximum(coverage[subset], w)
        a = np.sqrt(w * mass / np.hypot(1, h / scale))
        return sparse.diags(a * (axis * n).sum(1)), a * h, w

    _, stages, history = _solve(
        v,
        t,
        edges,
        axis,
        mask,
        s,
        iterations,
        observe,
        sections,
        outline_strength,
        limit,
        0.8,
        local_steps=local_steps,
    )
    positions = p.copy()
    report = {"bands": [], "observed": int((coverage > 0).sum())}
    if detail_guard is not None:
        length, budget = detail_guard
        if not np.isfinite([length, budget]).all() or length <= 0 or budget < 0:
            raise ValueError("invalid displacement detail budget")
    accepted = None
    for scale, stage in zip(s, stages):
        row = dict(scale=float(scale), accepted=True)
        if detail_guard is not None:
            detail = transfer_detail_error(v, t, stage, scale=length)
            row.update(detail_scale=detail.pop("scale"), **detail)
            row["accepted"] = row["fine_rms"] <= budget
        if row["accepted"]:
            positions[subset] = stage
            accepted = float(scale)
        report["bands"].append(row)
    changed = np.any(positions != p, axis=1)
    status = (
        "detail_rejected"
        if accepted is None
        else ("accepted" if changed.any() else "unchanged")
    )
    report.update(status=status, scale=accepted, changed=int(changed.sum()))
    return dict(
        positions=positions,
        faces=f.copy(),
        support=coverage,
        history=history,
        report=report,
    )
