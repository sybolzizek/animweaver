"""Offline reconstruction from posed depth and normal maps, without a carrier mesh."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy import sparse
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .observations import _unit, geometry_signature, topology
from .projection import project_camera
from .relief import Relief, _frame, _normalize, fit_relief
from .surface_frequency import split_residual


@dataclass
class DepthMap:
    camera: np.ndarray
    depth: np.ndarray
    normals: np.ndarray
    confidence: object = 1.0
    # Initial slope in world units per raw depth unit. Shift is estimated from ties.
    scale: float | None = None


@dataclass
class SurfaceTarget:
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    confidence: np.ndarray
    support: np.ndarray
    cameras: tuple = ()


def _rays(camera, uv):
    """Point on axial zero plane and derivative w.r.t. axial world depth."""
    frame = _frame(camera)
    rows = camera[None, :2] - uv[:, :, None] * camera[2]
    a = rows[:, :, :3] @ frame.T
    rhs = -np.stack((rows[:, :, 3], a[:, :, 2]), axis=2)
    xy = np.linalg.solve(a[:, :, :2], rhs)
    return xy[:, :, 0] @ frame[:2], xy[:, :, 1] @ frame[:2] + frame[2]


def _sample(image, xy):
    return map_coordinates(image, xy.T[::-1], order=1, mode="constant", cval=0.0)


def _prepare(v):
    m, d, n = (np.asarray(a, float) for a in (v.camera, v.depth, v.normals))
    if (
        m.shape != (3, 4)
        or not np.isfinite(m).all()
        or d.ndim != 2
        or min(d.shape) < 3
        or n.shape != (*d.shape, 3)
        or np.linalg.matrix_rank(m) < 3
    ):
        raise ValueError("expected a camera, depth and camera-space normals")
    w = _unit(v.confidence, d.shape).copy()
    w[~np.isfinite(d) | ~np.isfinite(n).all(2) | (np.linalg.norm(n, axis=2) < 1e-8)] = 0
    d = np.where(w > 0, d, 0.0)
    n = _normalize(np.where(w[:, :, None] > 0, n, 0.0))
    good = w > 0
    if good.sum() < 12:
        raise ValueError("insufficient valid pixels")
    scale = v.scale
    if scale is None:
        # Estimate a positive initial slope from the tangent-plane equation.
        # Use the local pixel pitch near the object-space origin as a seed.
        _, j = project_camera(np.zeros((1, 3)), m)
        pitch = 1 / np.linalg.norm(j[0], axis=1)
        dy, dx = np.gradient(d)
        inner = (distance_transform_edt(good) > 2) & (n[:, :, 2] < -0.55)
        slopes = np.hypot(n[:, :, 0] * pitch[0], n[:, :, 1] * pitch[1]) / np.maximum(
            -n[:, :, 2], 0.1
        )
        ratio = slopes / np.maximum(1e-12, np.hypot(dx, dy))
        usable = inner & (np.hypot(dx, dy) > 1e-10) & (slopes > 1e-8)
        if usable.sum() < 12:
            raise ValueError("supply an initial depth scale for flat maps")
        scale = float(np.median(ratio[usable]))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("expected positive depth scale")
    return DepthMap(m, d, n, w, scale)


def _triangulate(observations):
    # Eliminate each shared XYZ point with orthogonal ray projection.
    lhs = 0
    rhs = 0
    for origin, ray, weight in observations:
        r = _normalize(ray)
        h = (np.eye(3) - r[:, :, None] * r[:, None, :]) * weight[:, None, None]
        lhs = lhs + h
        rhs = rhs + (h @ origin[:, :, None])
    if (np.linalg.eigvalsh(lhs)[:, 0] < 1e-5).any():
        raise ValueError("insufficient parallax or disconnected ties")
    return np.linalg.solve(lhs, rhs)[:, :, 0]


def match_depth_views(
    views, images, *, ratio=0.78, max_error=4.0, spacing=12, min_angle=8.0
):
    """Mutual SIFT ties with spatial thinning and calibrated two-ray checks."""
    import cv2

    if (
        len(views) < 2
        or set(views) != set(images)
        or not 0 < ratio < 1
        or not 0 < min_angle < 90
        or not np.isfinite([max_error, spacing]).all()
        or min(max_error, spacing) <= 0
    ):
        raise ValueError("invalid views or matching settings")
    features = []
    detector = cv2.SIFT_create(contrastThreshold=0.012)
    matcher = cv2.BFMatcher()
    for k, v in views.items():
        image = np.asarray(images[k])
        if image.dtype != np.uint8 or image.shape != v.depth.shape:
            raise ValueError("expected registered grayscale bytes")
        mask = (_unit(v.confidence, image.shape) > 0.1).astype("uint8")
        pts, desc = detector.detectAndCompute(image, mask)
        if len(pts) < 2:
            raise ValueError("insufficient texture for automatic ties")
        features.append((np.array([p.pt for p in pts]), desc, v.camera))

    def match(a, b):
        return {
            (x.queryIdx, x.trainIdx): x.distance / y.distance
            for x, y in matcher.knnMatch(a, b, k=2)
            if x.distance < ratio * y.distance
        }

    ties = []
    for i, j in combinations(range(len(features)), 2):
        x, a, m = features[i]
        y, b, n = features[j]
        reverse = match(b, a)
        pairs = sorted(
            (max(score, reverse[v, u]), u, v)
            for (u, v), score in match(a, b).items()
            if (v, u) in reverse
        )
        if not pairs:
            continue
        _, u, v = zip(*pairs)
        left = x[list(u)]
        right = y[list(v)]
        o, d = _rays(m, left)
        h, e = _rays(n, right)
        ok = abs((_normalize(d) * _normalize(e)).sum(1)) < np.cos(np.deg2rad(min_angle))
        if not ok.any():
            continue
        left, right = left[ok], right[ok]
        w = np.ones(len(left))
        xyz = _triangulate([(o[ok], d[ok], w), (h[ok], e[ok], w)])
        ok = np.ones(len(xyz), bool)
        for cam, xy in [(m, left), (n, right)]:
            q = xyz @ cam[:, :3].T + cam[:, 3]
            ok &= (q[:, 2] > 1e-8) & (
                np.linalg.norm(q[:, :2] / np.maximum(q[:, 2:], 1e-8) - xy, axis=1)
                < max_error
            )
        taken = set()
        for src, dst in zip(left[ok], right[ok]):
            cells = {(idx, *np.floor(p / spacing)) for idx, p in [(i, src), (j, dst)]}
            if not taken.intersection(cells):
                track = np.full((len(views), 2), np.nan)
                track[i], track[j] = src, dst
                ties.append(track)
                taken.update(cells)
    return dict(
        zip(views, np.asarray(ties).reshape(-1, len(views), 2).transpose(1, 0, 2))
    )


def register_depths(
    views, tracks, *, tolerance, pixel_sigma=3.0, pose_sigma=0.025, fixed_cameras=False
):
    """Refine extrinsics and positive affine depth in the first camera's world frame.

    With fixed_cameras=True, do not fit rotation OR image-plane translation.
    Depth scale and bias are still estimated for every view.
    tracks[key] is Nx2 pixel xy with NaN pairs for occlusions. All rows name
    shared physical points. Camera intrinsics and reference pose stay fixed.
    tolerance is the expected depth noise in world units.
    """
    if (
        len(views) < 2
        or set(views) != set(tracks)
        or not np.isfinite([tolerance, pixel_sigma, pose_sigma]).all()
        or min(tolerance, pixel_sigma, pose_sigma) <= 0
    ):
        raise ValueError("expected aligned views, tracks and positive scales")
    keys = list(views)
    maps = [_prepare(views[k]) for k in keys]
    centers = [np.linalg.svd(v.camera)[2][-1] for v in maps]
    if any(abs(a @ b) > 1 - 1e-10 for a, b in combinations(centers, 2)):
        raise ValueError("expected distinct camera centers")
    obs = np.asarray([tracks[k] for k in keys], float)
    if (
        obs.ndim != 3
        or obs.shape[2] != 2
        or np.isinf(obs).any()
        or np.any(np.isnan(obs).any(2) != np.isnan(obs).all(2))
    ):
        raise ValueError(
            "expected matching Nx2 tracks with NaN pairs for missing observations"
        )
    seen = np.isfinite(obs[:, :, 0])
    if (seen.sum(0) < 2).any() or (seen.sum(1) < 4).any():
        raise ValueError("need four ties per camera and two cameras per tie")
    connected = {0}
    for _ in keys:
        connected.update(np.flatnonzero((seen & seen[list(connected)].any(0)).any(1)))
    if len(connected) != len(keys):
        raise ValueError("disconnected camera graph")
    rays = []
    samples = []
    for v, xy, active in zip(maps, obs, seen):
        safe = np.where(active[:, None], xy, 0.0)
        if ((safe < 0) | (safe > np.array(v.depth.shape[::-1]) - 1)).any():
            raise ValueError("tie outside image")
        origin, ray = _rays(v.camera, safe)
        rays.append((origin, ray, active.astype(float)))
        weights = _sample(v.confidence, safe) * active
        if (weights > 0.01).sum() < 3:
            raise ValueError("too few valid depth ties")
        samples.append((_sample(v.depth, safe), weights))
    seed = _triangulate(rays)
    initial = []
    for v, (d, w) in zip(maps, samples):
        initial.append(np.median((seed @ _frame(v.camera)[2] - v.scale * d)[w > 0.01]))
    pivot = np.median(seed, axis=0)

    def evaluate(x, output=False):
        poses = (
            np.zeros((len(keys) - 1, 5))
            if fixed_cameras
            else x[2 * len(keys) :].reshape(-1, 5)
        )
        cameras = [maps[0].camera]
        moved = [rays[0]]
        for v, (o, r, w), params in zip(maps[1:], rays[1:], poses):
            if fixed_cameras:
                cameras.append(v.camera.copy())
                moved.append((o, r, w))
                continue
            rot = Rotation.from_rotvec(pose_sigma * params[:3]).as_matrix()
            # In-plane shifts and rotation around the observed subject.
            shift = (
                pivot
                - rot @ pivot
                + tolerance * 0.4 * params[3:] @ _frame(v.camera)[:2]
            )
            m = v.camera.copy()
            m[:, :3] = m[:, :3] @ rot.T
            m[:, 3] -= m[:, :3] @ shift
            cameras.append(m)
            moved.append((o @ rot.T + shift, r @ rot.T, w))
        points = _triangulate(moved)
        errors = [poses.ravel()]
        calibrated = {}
        report = {}
        for i, (key, v, m, (raw, w), xy, active) in enumerate(
            zip(keys, maps, cameras, samples, obs, seen)
        ):
            a, b = x[i * 2 : i * 2 + 2]
            slope = v.scale * np.exp(0.55 * a)
            center = np.median(raw[w > 0.01])
            shift = initial[i] + b * tolerance + (v.scale - slope) * center
            residual = project_camera(points[active], m)[0] - xy[active]
            gap = points @ _frame(m)[2] - (slope * raw + shift)
            errors.extend(
                [
                    residual.ravel() / pixel_sigma,
                    gap * np.sqrt(w) / tolerance,
                    np.array([a]),
                ]
            )
            if output:
                report[key] = dict(
                    scale=float(slope),
                    shift=float(shift),
                    camera=m.tolist(),
                    median_px=float(np.median(np.linalg.norm(residual, axis=1))),
                    median_depth=float(np.median(abs(gap[w > 0.01]))),
                )
                calibrated[key] = DepthMap(
                    m, v.depth * slope + shift, v.normals, v.confidence, 1.0
                )
        if output:
            return dict(
                views=calibrated,
                points=points,
                tracks=dict(zip(keys, obs)),
                report=report,
            )
        return np.concatenate(errors)

    sol = least_squares(
        evaluate,
        np.zeros(2 * len(keys) if fixed_cameras else 7 * len(keys) - 5),
        loss="soft_l1",
        bounds=(-5.0, 5.0),
        max_nfev=80,
    )
    if not sol.success:
        raise ValueError("camera and depth registration did not converge")
    return evaluate(sol.x, True)


def _integrate(view, xy, points, stride, screen, pixel_sigma):
    from scipy.sparse.linalg import spsolve

    m = view.camera
    axis = _frame(m)
    w = view.confidence[::stride, ::stride]
    valid = w > 0.01
    uv = np.argwhere(valid)[:, ::-1] * stride
    if len(uv) < 12:
        raise ValueError("not enough valid surface pixels")
    origin, ray = _rays(m, uv)
    n = view.normals[::stride, ::stride][valid] @ axis
    d = view.depth[::stride, ::stride][valid]
    base = origin + ray * d[:, None]
    index = np.full(w.shape, -1)
    index[valid] = np.arange(len(uv))
    edges = np.vstack(
        [
            np.column_stack((index[s].ravel(), index[t].ravel()))
            for s, t in [(np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])]
        ]
    )
    i, j = edges[(edges >= 0).all(1)].T
    if not len(i):
        raise ValueError("isolated pixels")
    normal = _normalize(n[i] + n[j])

    def dot(u, v):
        return np.einsum("ij,ij->i", u, v)

    weight = np.sqrt(np.minimum(w[valid][i], w[valid][j])) * np.clip(
        dot(n[i], n[j]), 0, 1
    )
    # The corrected 3D edge must lie in the predicted tangent plane.
    A = sparse.csr_matrix(
        (
            np.column_stack(
                (-weight * dot(normal, ray[i]), weight * dot(normal, ray[j]))
            ).ravel(),
            np.column_stack((i, j)).ravel(),
            np.arange(len(i) + 1) * 2,
        ),
        shape=(len(i), len(uv)),
    )
    b = weight * dot(normal, base[i] - base[j])
    # At a perspective camera center all zero-plane origins coincide.
    pitch = np.median(
        np.linalg.norm(
            origin[j] - origin[i] + (ray[j] - ray[i]) * (0.5 * (d[i] + d[j]))[:, None],
            axis=1,
        )
    )
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("invalid integrated pixel pitch")
    diag = np.maximum(w[valid], 0.02) * (pitch / screen) ** 2
    rhs = A.T @ b
    # Soft, spatially distributed point constraints. Never bridge a masked gap.
    active = np.isfinite(xy).all(1)
    pred = project_camera(points[active], m)[0]
    tree = cKDTree(uv)
    for coord, err, target in zip(
        xy[active], np.linalg.norm(pred - xy[active], axis=1), points[active]
    ):
        if err > 3 * pixel_sigma:
            continue
        ids = np.array(tree.query_ball_point(coord, 2.5 * stride), int)
        if not len(ids):
            continue
        r = np.linalg.norm(uv[ids] - coord, axis=1) / stride
        anchor = np.exp(-0.5 * r**2) * w[valid][ids] / (1 + (err / pixel_sigma) ** 2)
        anchor /= 1 + ((target @ axis[2] - d[ids]) / screen) ** 4
        # Solve along the actual ray, including off-axis perspective pixels.
        denom = dot(n[ids], ray[ids])
        delta = np.where(
            denom < -0.35,
            dot(n[ids], target - base[ids]) / np.minimum(denom, -0.35),
            target @ axis[2] - d[ids],
        )
        diag[ids] += anchor
        rhs[ids] += anchor * delta
    z = d + spsolve((A.T @ A + sparse.diags(diag)).tocsc(), rhs)
    p = origin + ray * z[:, None]
    if not np.isfinite(p).all():
        raise ValueError("nonfinite integrated depth")
    depth = np.zeros(w.shape)
    depth[valid] = z
    incidence = np.clip(-dot(n, _normalize(ray)), 0, 1)
    conf = np.zeros(w.shape)
    conf[valid] = (
        w[valid]
        * incidence**2
        * np.minimum(1, distance_transform_edt(valid)[valid] / 3.0)
    )
    if not (conf > 0.02).any():
        raise ValueError("no front-facing samples")
    return (
        m,
        depth,
        conf,
        p[conf[valid] > 0.02],
        view.normals[::stride, ::stride] @ axis,
    )


def reconstruct_target(
    registration,
    *,
    voxel,
    truncation,
    screen,
    stride=2,
    pixel_sigma=3.0,
    max_voxels=16000000,
):
    """Integrate normals and triangulated ties, then extract the observed TSDF zero set."""
    from skimage.measure import marching_cubes
    from scipy.ndimage import minimum_filter

    if (
        not isinstance(stride, int)
        or stride < 1
        or not np.isfinite([voxel, truncation, screen, pixel_sigma]).all()
        or voxel <= 0
        or truncation < 2 * voxel
        or min(screen, pixel_sigma) <= 0
    ):
        raise ValueError("invalid surface grid scales")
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
    samples = np.vstack([g[3] for g in grids])
    lower = samples.min(0) - 2 * voxel
    size = np.ceil((samples.max(0) - lower) / voxel) + 3
    if np.prod(size) > max_voxels:
        raise ValueError("surface grid too large, crop masks or increase voxel size")
    size = tuple(size.astype(int))

    def measure(xyz, details=False):
        field = np.zeros(len(xyz))
        total = np.zeros(len(xyz))
        if details:
            direction = np.zeros_like(xyz)
            votes = []
        for m, d, w, _, normals in grids:
            q = xyz @ m[:, :3].T + m[:, 3]
            xy = q[:, :2] / np.maximum(q[:, 2:], 1.0e-8) / stride
            weight = _sample(w, xy)
            ids = np.flatnonzero((weight > 0.005) & (q[:, 2] > 1.0e-8))
            if not len(ids):
                continue
            coords = xy[ids]
            z = _sample(d * w, coords) / weight[ids]
            delta = z - xyz[ids] @ _frame(m)[2]
            u = delta / truncation
            score = weight[ids] * np.maximum(0, 1 - u**2) ** 2
            field[ids] += score * delta
            total[ids] += score
            if details:
                normals_at = _normalize(
                    np.column_stack(
                        [
                            _sample(channel, coords)
                            for channel in normals.transpose(2, 0, 1)
                        ]
                    )
                )
                direction[ids] += score[:, None] * normals_at
                vote = np.zeros_like(xyz)
                vote[ids] = normals_at * ((score > 0.025) & (abs(u) < 0.55))[:, None]
                votes.append(vote)
        if details:
            mean = _normalize(direction)
            support = np.zeros(len(xyz), int)
            for vote in votes:
                support += (mean * vote).sum(1) > 0.9
            return mean, np.clip(total, 0, 1), support
        return field / np.maximum(total, 1.0e-12), total

    field = np.empty(size, np.float32)
    valid = np.empty(size, bool)
    for start in range(0, field.size, 100000):
        ids = np.arange(start, min(field.size, start + 100000))
        xyz = lower + np.column_stack(np.unravel_index(ids, size)) * voxel
        signed, weight = measure(xyz)
        field.flat[ids] = signed
        valid.flat[ids] = weight > 0.025
    # Only contour cells with all eight corners observed. Unknown space stays open.
    cells = minimum_filter(valid, size=2, mode="constant", cval=0)
    if not cells.any() or field.min() >= 0 or field.max() <= 0:
        raise ValueError("no observed zero crossing")
    verts, faces, _, _ = marching_cubes(field, 0.0, mask=cells, allow_degenerate=False)
    verts = lower + verts.astype(float) * voxel
    normals, confidence, support = measure(verts, True)
    a, b, c = verts[faces].transpose(1, 0, 2)
    align = (_normalize(np.cross(b - a, c - a)) * normals[faces].mean(1)).sum(1)
    # Discard spurious sheets where competing depth bands meet backwards.
    sign = np.sign(np.median(align))
    keep = (sign * align > 0.25) & (confidence[faces].min(1) > 0.015)
    if not keep.any():
        raise ValueError("no consistently oriented surface")
    ids, rev = np.unique(faces[keep], return_inverse=True)
    tri = rev.reshape(-1, 3)
    if sign < 0:
        tri = tri[:, ::-1].copy()
    return SurfaceTarget(
        verts[ids],
        tri,
        normals[ids],
        confidence[ids],
        support[ids],
        tuple(g[0].copy() for g in grids),
    )


def transfer_topology(
    vertices,
    faces,
    target,
    levels,
    *,
    regions,
    limit,
    radius,
    min_views=2,
    min_cos=0.55,
    detail_guard=None,
    **options,
):
    """Fit source connectivity to compatible local target planes. Keep source indices."""
    p = np.asarray(vertices, float)
    f = np.asarray(faces)
    topo = topology(len(p), f)
    offset, normal, weight = _planes(p, f, target, regions, radius, min_views, min_cos)
    prior = Relief(
        topo, geometry_signature(p), offset, normal, weight, {}, target.cameras
    )
    if detail_guard is not None:
        scale, budget = detail_guard
        if not np.isfinite([scale, budget]).all() or scale <= 0 or budget < 0:
            raise ValueError(
                "expected positive detail scale and nonnegative RMS budget"
            )
    result = fit_relief(p, f, prior, levels, regions=regions, limit=limit, **options)
    if detail_guard is not None and result["report"]["status"] == "accepted":
        trial = result["positions"]
        detail = transfer_detail_error(p, f, trial, scale=scale)
        result["report"]["detail"] = detail
        if detail["fine_rms"] > budget:
            result["positions"] = p.copy()
            result["report"].update(status="detail_rejected", changed=0, max_step=0.0)
    result.update(faces=f.copy(), support=weight)
    return result


def _planes(p, f, target, regions, radius, min_views, min_cos):
    t = np.asarray(target.vertices, float)
    topology(len(t), target.faces)
    if (
        not np.isfinite([radius, min_cos]).all()
        or radius <= 0
        or not 0 <= min_cos < 1
        or not isinstance(min_views, int)
        or min_views < 1
        or not regions
        or np.shape(target.normals) != t.shape
        or np.shape(target.support) != (len(t),)
    ):
        raise ValueError("invalid target or correspondence controls")
    eligible = (target.support >= min_views) & (_unit(target.confidence, (len(t),)) > 0)
    n = _normalize(target.normals[eligible])
    q = t[eligible]
    conf = target.confidence[eligible]
    a, b, c = p[f].transpose(1, 0, 2)
    source = np.zeros_like(p)
    np.add.at(source, f.ravel(), np.repeat(np.cross(b - a, c - a), 3, axis=0))
    source = _normalize(source)
    active = np.flatnonzero(
        np.maximum.reduce([_unit(v, (len(p),)) for v in regions.values()]) > 0
    )
    weight = np.zeros(len(p))
    normal = np.zeros_like(p)
    offset = np.zeros(len(p))
    if len(q):
        tree = cKDTree(q)
        for start in range(0, len(active), 20000):
            ids = active[start : start + 20000]
            dist, idx = tree.query(p[ids], k=np.arange(1, min(12, len(q)) + 1))
            delta = q[idx] - p[ids, None]
            agreement = (n[idx] * source[ids, None]).sum(2)
            plane = (n[idx] * delta).sum(2)
            tangent = np.sqrt(np.maximum(0, dist**2 - plane**2))
            w = conf[idx] * np.clip((agreement - min_cos) / (1 - min_cos), 0, 1)
            w *= np.maximum(0, 1 - (dist / radius) ** 2) * np.maximum(
                0, 1 - (2 * tangent / radius) ** 2
            )
            coeff = w / np.maximum(1.0e-12, w.sum(1, keepdims=True))
            normal[ids] = _normalize((coeff[:, :, None] * n[idx]).sum(1))
            offset[ids] = (coeff * plane).sum(1)
            weight[ids] = w.max(1)
    return offset, normal, weight


def transfer_detail_error(vertices, faces, trial, *, scale):
    """Area-weighted noise in new displacement on the affected patch only."""
    p, q = np.asarray(vertices, float), np.asarray(trial, float)
    f = np.asarray(faces)
    topology(len(p), f)
    if p.shape != q.shape or not np.isfinite(scale) or scale <= 0:
        raise ValueError("expected matching positions and a positive detail scale")
    patch = f[np.any((q != p)[f], axis=(1, 2))]
    if not len(patch):
        return dict(scale=float(scale), fine_rms=0.0, motion_rms=0.0)
    ids, ix = np.unique(patch, return_inverse=True)
    delta = q[ids] - p[ids]
    bands = split_residual(p[ids], ix.reshape(-1, 3), delta, scale=scale)
    a, b, c = p[patch].transpose(1, 0, 2)
    mass = np.bincount(
        ix.ravel(), weights=np.repeat(np.linalg.norm(np.cross(b - a, c - a), axis=1), 3)
    )

    def rms(field):
        return float(np.sqrt(np.average((field**2).sum(1), weights=mass)))

    return dict(scale=float(scale), fine_rms=rms(bands["fine"]), motion_rms=rms(delta))
