"""Joint sparse calibrated landmark refinement in millimetres."""

import numpy as np
from operators.surface_edit.quality import inspect_surface
from scipy import sparse as sp
from scipy.optimize import least_squares
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation


def camera(points, target, oblique, confidence=None):
    """Return an orthographic camera with pixel coordinates increasing down."""
    mid = target[[468, 473]].mean(axis=0)
    scale = (target[152, 1] - mid[1]) / 108.0
    if not scale > 0:
        raise ValueError("Upright view required")
    yaw = 0.67 * np.sign(target[1, 0] - mid[0]) if oblique else 0.0
    use = (np.abs(points[:, 0]) < 51) & (points[:, 1] < 62)

    def matrix(a):
        return Rotation.from_rotvec(a[:3]).as_matrix()[:2] * np.exp(a[3]) * [[1], [-1]]

    gain = 1 if confidence is None else np.sqrt(confidence[: len(points)][use, None])

    def residual(a):
        return (
            (points[use] @ matrix(a).T + a[4:] - target[: len(points)][use]) * gain
        ).ravel()

    result = least_squares(
        residual,
        [0.0, yaw, 0.0, np.log(scale), *mid + [0.0, scale * 22]],
        loss="soft_l1",
        f_scale=scale * 1.6,
        max_nfev=60,
    )
    return np.c_[matrix(result.x), result.x[4:]]


def constrained_step(p, fs, left, right):
    """Penalize changes in offending edge vectors only; keep distant motion."""
    penalty = sp.csr_matrix(left.shape)
    for attempt in range(9):
        delta = spsolve((left + penalty).tocsc(), right).reshape(p.shape)
        if not np.isfinite(delta).all():
            raise ValueError("Ill-conditioned surface solve")
        report = inspect_surface(p, p + delta, fs, strict=False, min_normal_dot=0.12)
        if report["within_bounds"]:
            return delta, attempt
        bad = np.asarray(report["bad_triangles"], int).reshape(-1, 3)
        pairs = np.vstack(
            [
                np.asarray(report["bad_edges"], int).reshape(-1, 2),
                bad[:, :2],
                bad[:, 1:],
                bad[:, [2, 0]],
            ]
        )
        edges = np.unique(np.sort(pairs, axis=1), axis=0)
        C = sp.csr_matrix(
            (
                np.tile([1.0, -1.0], len(edges)),
                (np.arange(len(edges)).repeat(2), edges.ravel()),
            ),
            shape=(len(edges), len(p)),
        )
        penalty = penalty + sp.kron(C.T @ C, sp.eye(3), format="csr") * (2.5**attempt)
    raise ValueError(
        "Local surface repair could not satisfy orientation and stretch bounds"
    )


def refine(
    rest,
    faces,
    ids,
    bary,
    observations,
    skin_count,
    *,
    profile=None,
    confidence=None,
    coherent=False,
):
    """Camera/skin block. Disconnected optics have their own joint contact block."""
    source = np.asarray(rest, float)
    p = source[:skin_count]
    f = np.asarray(faces, int)
    fs = f[f.max(axis=1) < skin_count]
    row = np.repeat(np.arange(len(ids)), 3)
    A = sp.csr_matrix((bary.ravel(), (row, ids.ravel())), shape=(len(ids), len(p)))
    edges = np.vstack((fs[:, :2], fs[:, 1:], fs[:, [2, 0]]))
    G = sp.csr_matrix((np.ones(len(edges)), edges.T), shape=(len(p), len(p)))
    G = G + G.T
    L = sp.eye(len(p)) - sp.diags(1 / np.maximum(1, G.sum(1).A1)) @ G
    prior = np.full(len(p), 0.028)
    # Protect the base of the scan. Depth alone cannot classify a neck vertex.
    prior[:skin_count] += 1.2 * np.clip((-p[:skin_count, 1] - 139.0) / 30.0, 0, 1) ** 2
    reg = 1.4 * (L.T @ L) + sp.diags(prior)
    if coherent:
        # A profile constrains a line of sight, not a single isolated vertex.
        # Transfer the displacement to its one-ring, without smoothing the rest face.
        reg += 0.12 * (sp.diags(G.sum(1).A1) - G) + 2.6 * (L.T @ L)
    regularizer = sp.kron(reg, sp.eye(3), format="csr")
    if confidence is None:
        confidence = [None] * len(observations)
    q = p.copy()
    history = []
    for iteration in range(6 if profile is not None else 3):
        left = regularizer.copy()
        right = np.zeros(p.size)
        for j, target in enumerate(observations):
            M = camera(A @ q, target, j != 0, confidence[j])
            R = M[:, :3]
            k = np.linalg.norm(R[0])
            error = target[: len(ids)] - A @ q @ R.T - M[:, 3]
            weight = np.minimum(
                1.0, 2.5 * k / np.maximum(0.01, np.linalg.norm(error, axis=1))
            )
            weight[np.abs((A @ p)[:, 0]) > 55] *= 0.20 if j else 0.68
            if j:
                weight *= 0.74
                weight[(A @ p)[:, 0] * R[0, 2] > 0] *= 0.24
            if confidence[j] is not None:
                weight *= confidence[j][: len(ids)]
            J = sp.kron(A, R / k, format="csr")
            JW = J.T @ sp.diags(weight.repeat(2))
            left = left + JW @ J
            right += JW @ ((target[: len(ids)] - A @ p @ R.T - M[:, 3]) / k).ravel()
        rows = 0
        if profile is not None:
            J, b, weight = profile.system(p, q)
            JW = J.T @ sp.diags(weight)
            left = left + JW @ J
            right += JW @ b
            rows = int(np.count_nonzero(weight))
        delta, repairs = constrained_step(p, fs, left, right)
        candidate = p + delta
        q = q + 0.62 * (candidate - q) if profile is not None else candidate
        if not inspect_surface(p, q, fs, strict=False, min_normal_dot=0.12)[
            "within_bounds"
        ]:
            q = candidate
        history.append(
            dict(
                gain=1.0,
                profile_rows=rows,
                local_repairs=repairs,
                max_mm=float(np.linalg.norm(q - p, axis=1).max()),
            )
        )
    return (
        np.vstack((q, source[skin_count:])),
        np.array(
            [
                camera(A @ q, t, j != 0, confidence[j])
                for j, t in enumerate(observations)
            ]
        ),
        history,
    )
