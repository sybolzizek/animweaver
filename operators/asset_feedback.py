"""Reference-locked multiscale refinement of a registered visible mesh."""

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter
from .surface_edit.triangle_feedback import raster
from .surface_edit.projection import project_camera, locked_view_rays
from .surface_edit.reconstruction import _frame, _prepare, _sample
from .surface_edit.graph_fit import local_guard
from .surface_edit.render_gate import choose_render


def _buffer(p, f, v):
    xy, idx, b = raster(p, f, v.camera, v.depth.shape)
    z = np.full(v.depth.shape, np.nan)
    z[xy[:, 1], xy[:, 0]] = (b * (p @ _frame(v.camera)[2])[f[idx]]).sum(1)
    return xy, f[idx], b, z


def pixel_gate(base, candidate, f, views, tolerance, *, candidate_faces=None):
    """Fixed baseline-visible pixels. Lost coverage costs the full tolerance."""
    scores = {"base": {}, "candidate": {}}
    counts = {}
    for key, raw in views.items():
        v = _prepare(raw)
        a = _buffer(base, f, v)[-1]
        b = _buffer(candidate, f if candidate_faces is None else candidate_faces, v)[-1]
        good = (v.confidence > 0.5) & (abs(a - v.depth) < tolerance)
        counts[key] = int(good.sum())
        if counts[key] < 12:
            raise ValueError("insufficient visible pixels")
        for name, z in [("base", a), ("candidate", b)]:
            err = np.minimum(
                tolerance, np.nan_to_num(abs(z[good] - v.depth[good]), nan=tolerance)
            )
            scores[name][key] = dict(
                mean=float(err.mean()), p90=float(np.percentile(err, 90))
            )
    winner, report = choose_render(scores)
    return dict(winner=winner, counts=counts, scores=scores, report=report)


def _edges(p, f, sharp):
    # Separate true creases and boundaries from pigment edges.
    a, b, c = p[f].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    n /= np.maximum(1e-12, np.linalg.norm(n, axis=1, keepdims=True))
    pairs = np.sort(np.stack((f, np.roll(f, 1, axis=1)), 2).reshape(-1, 2), 1)
    e, idx, count = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(e), 3))
    np.add.at(sums, idx.ravel(), np.repeat(n, 3, 0))
    crease = (count != 2) | (np.linalg.norm(sums, axis=1) < 2 * np.cos(sharp / 2))
    return e, crease


def refine(
    vertices,
    faces,
    proposal,
    views,
    images,
    *,
    regions,
    pins,
    limit,
    scales=(2.0, 0.7),
    sharp=1.05,
):
    """Estimate displacement along primary rays. Secondary cameras supply parallax."""
    p = np.asarray(vertices, float)
    f = np.asarray(faces)
    if (
        len(views) < 2
        or set(images) != set(views)
        or not len(scales)
        or not 0 < sharp < np.pi
        or not np.isfinite(scales).all()
        or min(scales) <= 0
    ):
        raise ValueError("need aligned images, views and positive scales")
    prepared = {k: _prepare(v) for k, v in views.items()}
    gray = {}
    for k, v in prepared.items():
        a = np.asarray(images[k], float)
        if a.ndim == 3 and a.shape[-1] == 3:
            a = a @ np.array([0.299, 0.587, 0.114])
        if a.shape != v.depth.shape or not np.isfinite(a).all():
            raise ValueError("unaligned image")
        if np.asarray(images[k]).dtype == np.uint8:
            a /= 255
        if a.min() < 0 or a.max() > 1:
            raise ValueError("expected uint8 or normalized images")
        gray[k] = a
    key = next(iter(views))
    ref = prepared[key]
    axis = _frame(ref.camera)[2]
    rays = locked_view_rays(p, ref.camera, toward=axis)
    mobile = np.maximum.reduce(
        [np.broadcast_to(w, (len(p),)) for w in regions.values()]
    ).astype(float)
    mobile = np.clip(mobile, 0, 1)
    if pins is not None:
        mobile[np.asarray(pins, dtype=int)] = 0
    e, crease = _edges(p, f, sharp)
    mobile[np.unique(e[crease])] = 0
    edge = e[~crease]
    D = sparse.csr_matrix(
        (
            np.tile([1.0, -1.0], len(edge)),
            (np.arange(len(edge)).repeat(2), edge.ravel()),
        ),
        shape=(len(edge), len(p)),
    )
    prior = ((proposal - p) * rays).sum(1) / limit
    current = p.copy()
    logs = []
    for sigma in scales:
        xy, tri, bary, z = _buffer(current, f, ref)
        x, y = xy.T
        use = (ref.confidence[y, x] > 0.05) & (
            abs(z[y, x] - ref.depth[y, x]) < 2 * limit
        )
        rows = np.flatnonzero(use)
        rows = rows[:: max(1, int(np.ceil(len(rows) / 80000)))]
        x, y = x[rows], y[rows]
        t, b = tri[rows], bary[rows]
        if not len(t):
            raise ValueError("no visible reference")
        W = sparse.csr_matrix(
            (b.ravel(), (np.arange(len(t)).repeat(3), t.ravel())),
            shape=(len(t), len(p)),
        )
        refgray = gaussian_filter(gray[key], sigma)[y, x]
        conf = ref.confidence[y, x]
        jac = []
        res = []
        weights = []
        checks = []

        def position(q):
            def depth(g):
                return g @ ref.camera[2, :3] + ref.camera[2, 3]

            beta = b * (depth(current) / depth(q))[t]
            return np.einsum("ij,ijk->ik", beta / beta.sum(1, keepdims=True), q[t])

        def residual(q, v, image, buf):
            pos = position(q)
            uv, J = project_camera(pos, v.camera)
            u, row = np.rint(uv).astype(int).T
            good = (u >= 0) & (u < buf.shape[1]) & (row >= 0) & (row < buf.shape[0])
            u = u.clip(0, buf.shape[1] - 1)
            row = row.clip(0, buf.shape[0] - 1)
            d = pos @ _frame(v.camera)[2]
            good &= (abs(buf[row, u] - d) < limit * 0.65) & (
                abs(v.depth[row, u] - d) < 2 * limit
            )
            return (
                _sample(image, uv) - refgray,
                good * conf * v.confidence[row, u],
                uv,
                J,
            )

        for k, v in prepared.items():
            if k == key:
                continue
            image = gaussian_filter(gray[k], sigma)
            err, w, uv, J = residual(current, v, image, _buffer(current, f, v)[-1])
            dy, dx = np.gradient(image)
            grad = np.stack([_sample(dx, uv), _sample(dy, uv)], 1)
            # Fixed screen pixels change perspective weights as corners move.
            zc = ref.camera[2, :3]
            dz = (rays @ zc) / (current @ zc + ref.camera[2, 3])
            tangent = rays[t] - (current[t] - position(current)[:, None]) * dz[t, None]
            slope = np.einsum("ij,ijk,ilk->il", grad, J, tangent) * limit
            weight = w / (1 + (err / 0.10) ** 2)
            jac.append(
                sparse.csr_matrix(
                    ((slope * b).ravel(), (np.arange(len(t)).repeat(3), t.ravel())),
                    shape=W.shape,
                )
            )
            res.append(err)
            weights.append(weight)
            checks.append((v, image))
        support = W.T @ sum(weights)
        if not (support > 0).any():
            raise ValueError("no co-visible samples")
        at = ((current - p) * rays).sum(1) / limit
        smooth = 0.004 * sigma
        L = smooth * (D.T @ D)
        A = L + sparse.diags(0.001 + 0.001 * support)
        rhs = 0.001 * support * (prior - at) - L @ at
        for j, r, w in zip(jac, res, weights):
            jt = j.T @ sparse.diags(w)
            A += jt @ j
            rhs -= jt @ r
        step = sparse.linalg.spsolve(A.tocsc(), rhs)
        blend = mobile * np.minimum(1, support / 4)
        step = np.clip(step * blend, -1 - at, 1 - at)
        trial, _ = local_guard(p, f, current, current + limit * step[:, None] * rays)

        def cost(q):
            loss = np.zeros(len(t))
            for (v, img), w in zip(checks, weights):
                err, ok, _, _ = residual(q, v, img, _buffer(q, f, v)[-1])
                loss += w * np.where(ok > 0, abs(err), 1.0)
            # Protect the observed primary sheet against depth order swaps.
            visible = _buffer(q, f, ref)[-1][y, x]
            hidden = ~(abs(visible - position(q) @ axis) < 1e-6)
            return W.T @ np.where(hidden, sum(weights), loss)

        before = cost(current)
        after = cost(trial)
        keep = (after < before) & (blend > 0)
        mixed, _ = local_guard(p, f, current, np.where(keep[:, None], trial, current))
        final = cost(mixed)
        accepted = bool(final.sum() < before.sum())
        previous = current
        if accepted:
            current = mixed
        logs.append(
            dict(
                sigma=float(sigma),
                visible=len(t),
                supported=int((support > 0).sum()),
                retained=int(
                    np.count_nonzero(np.linalg.norm(mixed - previous, axis=1) > 1e-12)
                )
                if accepted
                else 0,
                before=float(before.sum()),
                after=float(final.sum() if accepted else before.sum()),
            )
        )
    return current, logs
