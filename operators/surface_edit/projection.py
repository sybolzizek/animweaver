import numpy as np


class InvalidDepth(ValueError):
    """A trial surface left the camera's projectable half-space."""


def _edge_fraction(t, z0, z1):
    """Convert the screen-space fraction on an edge to a 3D fraction."""
    return t * z0 / ((1 - t) * z1 + t * z0)


def _active_pixels(target, weight):
    """Exclude missing contour samples before correspondence and visibility."""
    xy = np.asarray(target, float)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("expected Nx2 pixels")
    w = np.broadcast_to(np.asarray(weight, float), (len(xy),))
    active = w > 0
    if not np.isfinite(w).all() or (w < 0).any() or not np.isfinite(xy[active]).all():
        raise ValueError("invalid pixel weights or targets")
    return xy[active], w[active], active


def project_camera(p, matrix):
    m = np.asarray(matrix, float)
    if m.shape != (3, 4):
        raise ValueError("3x4 camera expected")
    q = np.asarray(p) @ m[:, :3].T + m[:, 3]
    if not np.isfinite(q).all() or (q[:, 2] <= 1e-8).any():
        raise InvalidDepth("invalid projection depth")
    uv = q[:, :2] / q[:, 2:]
    return uv, (m[:2, :3] - uv[:, :, None] * m[2, :3]) / q[:, 2:, None]


def locked_view_rays(points, camera, *, toward):
    """Unit 3D displacement axes that preserve a calibrated view exactly.

    Orient each axis into the hemisphere of the supplied object-space
    direction. Multiply by signed relief in mesh units. Recheck depth and
    mesh quality after applying the displacement. Visibility can change.
    """
    p, guide = np.asarray(points, float), np.asarray(toward, float)
    if (p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all()
            or guide.shape != (3,) or not np.isfinite(guide).all()
            or np.linalg.norm(guide) == 0):
        raise ValueError("expected finite Nx3 points and a nonzero XYZ direction")
    _, jac = project_camera(p, camera)
    length = np.linalg.norm(jac, axis=2, keepdims=True)
    if (length == 0).any():
        raise ValueError("singular camera projection")
    j = jac / length
    rays = np.cross(j[:, 0], j[:, 1])
    norm = np.linalg.norm(rays, axis=1, keepdims=True)
    if (norm < 1e-10).any():
        raise ValueError("singular camera projection")
    rays /= norm
    dot = rays @ (guide / np.linalg.norm(guide))
    if (np.abs(dot) < 1e-10).any():
        raise ValueError("ambiguous ray orientation")
    return rays * np.sign(dot)[:, None]


def landmark_offsets(points, observations, *, damping=0.0):
    """Solve per-point local XYZ corrections from weighted pixel offsets.

    Each observation contains camera, Nx2 pixel offsets and a scalar or
    per-point weight. Zero weight omits an observation. Unseen directions
    use the minimum-norm solution. Reproject after a perspective step.
    """
    p = np.asarray(points, float)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not len(p)
        or not np.isfinite(p).all()
        or not np.isfinite(damping)
        or damping < 0
    ):
        raise ValueError("Invalid points or damping")
    matrix = np.zeros((len(p), 3, 3))
    rhs = np.zeros((len(p), 3))
    for camera, delta, weight in observations:
        w = np.broadcast_to(np.asarray(weight, float), (len(p),))
        d = np.asarray(delta, float)
        if d.shape != (len(p), 2) or not np.isfinite(w).all() or np.any(w < 0):
            raise ValueError("Invalid landmark observations")
        use = w > 0
        if not np.isfinite(d[use]).all():
            raise ValueError("Missing active offset")
        _, j = project_camera(p[use], camera)
        jt = j.transpose(0, 2, 1) * w[use, None, None]
        matrix[use] += jt @ j
        rhs[use] += (jt @ d[use, :, None])[:, :, 0]
    return (
        np.linalg.pinv(matrix + damping * np.eye(3), hermitian=True) @ rhs[..., None]
    )[..., 0]


def registered_offsets(points, views, *, cutoff, damping=0.0, holdout=None):
    """Lift aligned residual pairs to XYZ. Residuals use object units."""
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("positive cutoff required")
    n = len(points)
    excluded = np.zeros(n, bool) if holdout is None else np.asarray(holdout)
    if excluded.shape != (n,) or excluded.dtype != bool:
        raise ValueError("expected boolean holdout mask")
    observations = []
    reports = []
    for camera, source, target, weight in views:
        m = np.asarray(camera, float)
        if m.shape != (3, 4) or not np.allclose(m[2], [0, 0, 0, 1]):
            raise ValueError("orthographic camera required")
        axes = m[:2, :3]
        scale = np.linalg.norm(axes[0])
        if not scale > 0 or not np.allclose(
            (axes / scale) @ (axes / scale).T, np.eye(2)
        ):
            raise ValueError("expected orthogonal axes of equal length")
        a, b = np.asarray(source, float), np.asarray(target, float)
        w = np.broadcast_to(np.asarray(weight, float), (n,))
        if (
            a.shape != (n, 2)
            or b.shape != a.shape
            or not np.isfinite(w).all()
            or (w < 0).any()
        ):
            raise ValueError("invalid residual pair or weight")
        valid = np.isfinite(a).all(1) & np.isfinite(b).all(1) & (w > 0)
        delta = np.zeros_like(a)
        delta[valid] = b[valid] - a[valid]
        distance = np.linalg.norm(delta, axis=1)
        test = distance[valid & excluded]
        use = valid & ~excluded
        reports.append(
            dict(
                used=int(use.sum()),
                held=int(test.size),
                mean_error=float(test.mean()) if test.size else None,
            )
        )
        observations.append(
            (m, delta * scale, w * use * (cutoff / np.maximum(distance, cutoff)))
        )
    if not observations:
        raise ValueError("missing views")
    return landmark_offsets(points, observations, damping=damping), reports
