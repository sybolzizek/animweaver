"""Local oriented contours. A seed identifies the feature, not its target location."""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from .projection import project_camera


def trace_edge(source, target, seed, *, radius=6, step=0.5, visible=None, threshold=5):
    """Match a signed source edge along seed normals with a smooth offset path."""
    a, b = map(lambda x: np.asarray(x, float), (source, target))
    p = np.asarray(seed, float)
    if (
        a.ndim != 2
        or b.shape != a.shape
        or p.ndim != 2
        or p.shape[1] != 2
        or len(p) < 3
        or not np.isfinite(p).all()
        or not 0 < step <= radius
        or threshold <= 0
    ):
        raise ValueError("invalid images, seed or search parameters")
    t = np.gradient(p, axis=0)
    length = np.linalg.norm(t, axis=1)
    if np.any(length < 1e-7):
        raise ValueError("degenerate tangent")
    n = t[:, ::-1] * [-1, 1] / length[:, None]
    offsets = np.arange(-int(radius / step), int(radius / step) + 1) * step
    q = p[:, None, :] + offsets[None, :, None] * n[:, None, :]

    def response(im):
        gy, gx = np.gradient(gaussian_filter(im, 0.85))
        g = np.stack(
            [
                map_coordinates(v, q[:, :, ::-1].transpose(2, 0, 1), order=3)
                for v in (gx, gy)
            ],
            axis=-1,
        )
        return (g * n[:, None]).sum(2)

    def path(score):
        cost = -score.copy()
        prev = np.zeros_like(cost, dtype=int)
        penalty = 0.32 * (offsets[:, None] - offsets) ** 2
        for i in range(1, len(p)):
            v = cost[i - 1, :, None] + penalty
            prev[i] = v.argmin(0)
            cost[i] += v.min(0)
        ix = np.empty(len(p), int)
        ix[-1] = cost[-1].argmin()
        for i in range(len(p) - 2, -1, -1):
            ix[i] = prev[i + 1, ix[i + 1]]
        return offsets[ix], score[np.arange(len(p)), ix]

    valid = ((q >= 1) & (q < np.array(a.shape[::-1]) - 1)).all((1, 2))
    if visible is not None:
        valid &= np.asarray(visible, bool)
    ga, gb = response(a), response(b)
    u, _ = path(
        2 * np.arcsinh(abs(ga) / threshold) * valid[:, None] - 0.32 * offsets**2
    )
    sa = ga[np.arange(len(p)), np.rint(u / step).astype(int) + len(offsets) // 2]
    active = valid & (abs(sa) >= threshold)
    signed = gb * np.sign(sa[:, None])
    v, _ = path(
        2 * np.arcsinh(signed / threshold) * active[:, None]
        - 0.042 * (offsets - u[:, None]) ** 2
    )
    strength = signed[
        np.arange(len(p)), np.rint(v / step).astype(int) + len(offsets) // 2
    ]
    keep = active & (strength >= threshold) & (abs(v) < offsets[-1])
    return dict(
        normal=n,
        offset=v - u,
        weight=keep * np.clip(np.minimum(abs(sa), strength) / (3 * threshold), 0, 1),
        source=p + u[:, None] * n,
        target=p + v[:, None] * n,
    )


def fit_curve(points, views, *, ridge=0.15, smooth=2.0):
    """Regularized point-to-line fitting. Unsupported rows stay fixed."""
    from scipy.sparse import diags, kron, eye, block_diag, coo_matrix
    from scipy.sparse.linalg import spsolve

    p = np.asarray(points, float)
    count = len(p)
    if count < 3 or ridge <= 0 or smooth < 0:
        raise ValueError("invalid fit settings")
    mat = np.zeros((count, 3, 3))
    rhs = np.zeros_like(p)
    support = np.zeros(count, int)
    for camera, trace in views:
        _, j = project_camera(p, camera)
        row = np.einsum("ni,nij->nj", trace["normal"], j)
        w = trace["weight"]
        if np.any(w < 0) or not np.isfinite(w).all():
            raise ValueError("invalid confidence")
        mat += w[:, None, None] * row[:, :, None] * row[:, None, :]
        rhs += (w * trace["offset"])[:, None] * row
        support += w > 0
    D = kron(diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(count - 2, count)), eye(3))
    H = (
        block_diag([coo_matrix(x) for x in mat])
        + ridge * eye(3 * count)
        + smooth * (D.T @ D)
    ).tocsr()
    keep = np.repeat(support >= 2, 3)
    delta = np.zeros(3 * count)
    if keep.any():
        delta[keep] = spsolve(H[keep][:, keep], rhs.ravel()[keep])
    return delta.reshape(-1, 3), support


def check_curve(points, delta, support, heldout, *, min_samples=6):
    """Compare projected normal errors against an unused, fixed edge trace."""
    m, t = heldout
    keep = (np.asarray(support) >= 2) & (t["weight"] > 0)
    n = int(keep.sum())
    if min_samples < 1:
        raise ValueError("min_samples must be positive")
    if n < min_samples:
        return dict(samples=n, status="insufficient")
    u, _ = project_camera(points, m)
    v, _ = project_camera(np.asarray(points) + delta, m)
    before = t["offset"][keep]
    after = before - ((v - u) * t["normal"]).sum(1)[keep]
    a, b = [float(np.mean(abs(x))) for x in (before, after)]
    return dict(samples=n, before=a, after=b, status="improved" if b < a else "no_gain")


def radial_profile(points, target, *, center, bins=48, smoothness=12.0, limit=5.0):
    """Symmetric lower arc in XY (Y up). Supply a depth-filtered contour pool.
    Returns angle, observed radius, target radius and bounded radial correction.
    """
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter1d

    def polar(p):
        xy = np.asarray(p, float) - np.asarray(center, float)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
            raise ValueError("expected finite XY samples")
        return np.arctan2(abs(xy[:, 0]), -xy[:, 1]), np.linalg.norm(xy, axis=1)

    if (
        bins < 4
        or not np.isfinite([smoothness, limit]).all()
        or smoothness < 0
        or limit <= 0
    ):
        raise ValueError("invalid radial settings")
    a, r = polar(points)
    t, v = polar(target)
    order = np.argsort(t)
    t, v = t[order], v[order]
    if len(t) < 3 or np.any(np.diff(t) < 1e-6):
        raise ValueError("need distinct ordered rays")
    grid = np.linspace(t[0], t[-1], bins)
    half = (grid[1] - grid[0]) * 0.65
    observed = np.array([np.max(r[abs(a - k) <= half], initial=0.0) for k in grid])
    valid = observed > 0
    if valid.sum() < 3:
        raise ValueError("insufficient radial coverage")
    goal = PchipInterpolator(t, v)(grid)
    D = np.diff(np.eye(bins), 2, axis=0)
    A = np.diag(valid.astype(float)) + smoothness * D.T @ D
    A[:2, :2] += smoothness * np.array([[1.0, -1.0], [-1.0, 1.0]])
    shift = np.linalg.solve(A, valid * (goal - observed))
    return np.column_stack(
        [grid, observed, goal, np.clip(gaussian_filter1d(shift, 1), -limit, limit)]
    )
