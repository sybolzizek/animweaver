"""Material section samples and analytic differential constraints."""

import numpy as np
from scipy import sparse as sp


def section_rows(vertices, edges, origin, normal):
    """Sparse blend rows for rest-plane crossings. Sort by arc before curvature."""
    p = np.asarray(vertices, float)
    e = np.asarray(edges)
    n = np.asarray(normal, float)
    if (
        n.shape != (3,)
        or not np.isfinite(n).all()
        or not np.linalg.norm(n)
        or np.shape(origin) != (3,)
        or not np.isfinite(origin).all()
    ):
        raise ValueError("invalid section plane")
    if (
        e.ndim != 2
        or e.shape[1] != 2
        or not np.issubdtype(e.dtype, np.integer)
        or (e < 0).any()
        or (e >= len(p)).any()
    ):
        raise ValueError("invalid edges")
    d = (p - origin) @ n
    a, b = np.unique(np.sort(e, axis=1), axis=0).T
    use = d[a] * d[b] < 0
    exact = np.intersect1d(np.unique(e), np.flatnonzero(d == 0))
    a, b = np.r_[a[use], exact], np.r_[b[use], exact]
    t = np.divide(d[a], d[a] - d[b], out=np.zeros(len(a)), where=a != b)
    return sp.coo_matrix(
        (np.r_[1 - t, t], (np.tile(np.arange(len(a)), 2), np.r_[a, b])),
        shape=(len(a), len(p)),
    ).tocsr()


def _unit(x):
    length = np.linalg.norm(x, axis=1)
    if (length < 1e-12).any() or not np.isfinite(length).all():
        raise ValueError("degenerate differential sample")
    u = x / length[:, None]
    return (
        u,
        length,
        (np.eye(3) - u[:, :, None] * u[:, None, :]) / length[:, None, None],
    )


def _skew(x):
    return np.cross(np.eye(3)[None, :, :], x[:, None, :])


def differential(x, kind):
    """Nx3x3 triples -> oriented unit normals or arc-length curvature vectors, plus Jacobians."""
    a, b, c = np.asarray(x, float).transpose(1, 0, 2)
    if kind == "normals":
        u, v = b - a, c - a
        value, _, j = _unit(np.cross(u, v))
        jb, jc = j @ (-_skew(v)), j @ _skew(u)
        return value, (-jb - jc, jb, jc)
    if kind != "curvatures":
        raise ValueError("unknown differential")
    u, left, du = _unit(b - a)
    v, r, dv = _unit(c - b)
    h = (left + r) / 2
    value = (v - u) / h[:, None]
    ja = (du + 0.5 * value[:, :, None] * u[:, None, :]) / h[:, None, None]
    jc = (dv - 0.5 * value[:, :, None] * v[:, None, :]) / h[:, None, None]
    return value, (ja, -ja - jc, jc)


def surface_rows(q, kind, rows, goal, derive):
    """Rows map mesh vertices to samples. Triples are consecutive for differential goals."""
    B = sp.csr_matrix(rows, dtype=float)
    if (
        B.shape[1] != len(q)
        or not len(B.data)
        or not np.isfinite(B.data).all()
        or not np.allclose(np.asarray(B.sum(1)), 1)
    ):
        raise ValueError("invalid material samples")
    x = B @ q
    J = None
    if kind == "sections":
        if derive:
            J = sp.kron(B, sp.eye(3), format="csr")
    else:
        if len(x) % 3:
            raise ValueError("expected triples")
        x, blocks = differential(x.reshape(-1, 3, 3), kind)
        if derive:
            count = len(x)
            J = sum(
                sp.bsr_matrix(
                    (
                        np.ascontiguousarray(block),
                        np.arange(count),
                        np.arange(count + 1),
                    ),
                    shape=(3 * count, 3 * count),
                )
                @ sp.kron(B[i::3], sp.eye(3), format="csr")
                for i, block in enumerate(blocks)
            )
    if np.shape(goal) != x.shape:
        raise ValueError("goal shape mismatch")
    if kind == "normals":
        goal = _unit(np.asarray(goal, float))[0]
    return x - goal, J


def sample_grid_field(field, coordinates, *, order=3):
    """Interpolate a regular H x W x C displacement grid at XY grid coordinates."""
    from scipy.ndimage import map_coordinates

    v = np.asarray(field, float)
    xy = np.asarray(coordinates, float)
    if (
        v.ndim != 3
        or min(v.shape) < 1
        or xy.ndim != 2
        or xy.shape[1] != 2
        or order not in (1, 3)
        or not np.isfinite(v).all()
        or not np.isfinite(xy).all()
    ):
        raise ValueError("invalid grid or samples")
    return np.column_stack(
        [
            map_coordinates(channel, xy[:, ::-1].T, order=order, mode="nearest")
            for channel in v.transpose(2, 0, 1)
        ]
    )
