"""Inverse cutting on registered quad grids. SciPy is needed only for drafting."""

import numpy as np
from .tailoring import Pattern
from .pattern_cut import relax_sewn
from .sewn_motion import solve


def develop(grid, ease=(1.0, 1.0), *, previous=None, feedback=0.0):
    """Minimize metric distortion of warp, weft and biases. Ease is (row, column)."""
    from scipy.optimize import minimize

    p = np.asarray(grid, float)
    if (
        p.ndim != 3
        or p.shape[-1] != 3
        or min(p.shape[:2]) < 2
        or not np.isfinite(p).all()
    ):
        raise ValueError("expected placed M x N x 3")
    if np.shape(ease) != (2,) or not np.isfinite(ease).all() or min(ease) <= 0:
        raise ValueError("invalid ease")
    norm = lambda a: np.linalg.norm(a, axis=-1)
    m, n = p.shape[:2]
    x = np.cumsum(np.column_stack((np.zeros(m), norm(np.diff(p, axis=1)))), axis=1)
    y = np.r_[0, np.cumsum(np.median(norm(np.diff(p, axis=0)), axis=1))]
    init = np.stack(
        (
            (x - x[:, -1:] * 0.5) * ease[1],
            np.broadcast_to(y[:, None] * ease[0], x.shape),
        ),
        axis=2,
    )
    a = np.arange(m * n).reshape(m, n)
    i, j, k, l = (v.ravel() for v in (a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]))
    u = np.concatenate([a[:-1].ravel(), a[:, :-1].ravel(), i, j])
    v = np.concatenate([a[1:].ravel(), a[:, 1:].ravel(), k, l])
    lengths = norm(p.reshape(-1, 3)[u] - p.reshape(-1, 3)[v])
    if lengths.min() < 1e-7:
        raise ValueError("collapsed edge")
    lengths *= np.where(
        v - u == n, ease[0], np.where(v - u == 1, ease[1], np.mean(ease))
    )
    if previous is not None:
        from scipy.ndimage import gaussian_filter

        rest, worn = map(lambda x: np.asarray(x, float), previous)
        if (
            rest.shape != (m, n, 2)
            or worn.shape != p.shape
            or not 0 <= feedback <= 1
            or not np.isfinite(worn).all()
            or not np.isfinite(rest).all()
        ):
            raise ValueError("invalid rest / worn pair")

        def ratios(axis):
            before = norm(np.diff(rest, axis=axis))
            after = norm(np.diff(worn, axis=axis))
            if np.any(before < 1e-9):
                raise ValueError("collapsed rest edges")
            strain = gaussian_filter(
                np.log(np.maximum(after / before, 0.5)), (2.0, 1.5)
            )
            pad = [(0, 0), (0, 0)]
            pad[axis] = (0, 1)
            return np.pad(strain, pad, mode="edge").ravel()

        warp, weft = ratios(0), ratios(1)
        strain = np.where(
            v - u == n,
            warp[u],
            np.where(v - u == 1, weft[u], (warp[u] + weft[u]) * 0.5),
        )
        lengths *= np.exp(-feedback * np.clip(strain, -0.06, 0.06))
    # Signed area barrier prevents the reflected solution of length-only springs.
    b, c, d = np.r_[i, k], np.r_[j, l], np.r_[l, j]
    target = norm(
        np.cross(
            p.reshape(-1, 3)[c] - p.reshape(-1, 3)[b],
            p.reshape(-1, 3)[d] - p.reshape(-1, 3)[b],
        )
    )

    def fun(z):
        q = z.reshape(-1, 2)
        e = q[u] - q[v]
        h = norm(e)
        r = h - lengths
        g = e * (r / np.maximum(h, 1e-12))[:, None]
        f = q[c] - q[b]
        t = q[d] - q[b]
        area = f[:, 0] * t[:, 1] - f[:, 1] * t[:, 0]
        pen = np.minimum(area - 0.4 * target, 0) / np.maximum(target, 1e-12)
        gc = t[:, ::-1] * [1, -1] * pen[:, None] * 3
        gd = f[:, ::-1] * [-1, 1] * pen[:, None] * 3
        indices = np.concatenate((u, v, c, d, b))
        gradient = np.vstack((g, -g, gc, gd, -gc - gd))
        return 0.5 * (r @ r + 3 * np.sum(target * pen**2)), np.column_stack(
            [np.bincount(indices, w, minlength=m * n) for w in gradient.T]
        ).ravel()

    res = minimize(
        fun,
        init.ravel(),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=220, ftol=1e-12),
    )
    q = res.x.reshape(-1, 2)
    f = q[c] - q[b]
    t = q[d] - q[b]
    if np.any(f[:, 0] * t[:, 1] <= f[:, 1] * t[:, 0]):
        raise ValueError("folded flat pattern, split the chart")
    return q.reshape(m, n, 2)


def inspect_seams(pattern):
    """Check oriented manifold joins and return free boundary and seam lengths."""
    rest, p, faces, _, _ = pattern.arrays()
    _, _, idx = pattern.join(p)
    edges = {}
    for a, b in zip(faces.ravel(), np.roll(faces, -1, axis=1).ravel()):
        i, j = idx[a], idx[b]
        if i == j:
            raise ValueError("seam collapses an edge")
        edges.setdefault(tuple(sorted((i, j))), []).append((i, a, b))
    free = []
    paired = []
    for key, group in edges.items():
        if len(group) == 1:
            free.append(key)
            continue
        if len(group) > 2 or group[0][0] == group[1][0]:
            raise ValueError("non-manifold or inverted seam")
        (_, a, b), (_, c, d) = group
        if a != d or b != c:
            paired.append(
                [
                    *key,
                    np.linalg.norm(rest[a] - rest[b]),
                    np.linalg.norm(rest[c] - rest[d]),
                ]
            )
    return np.array(free, int).reshape(-1, 2), np.array(paired, float).reshape(-1, 4)


def drape(pattern, pins, colliders, *, frames=16, limit=0.025, **settings):
    """Settle a static fitting pose, retaining raw motion and one welded render topology."""
    free, seams = inspect_seams(pattern)
    _, p, _, _, _ = pattern.arrays()
    ref, _, _ = pattern.join(p)
    raw, faces, index = solve(
        pattern, np.broadcast_to(p, (frames, *p.shape)), pins, colliders, **settings
    )
    fitted = relax_sewn(raw, np.broadcast_to(ref, raw.shape), faces, limit=limit)
    return dict(
        raw=raw, points=fitted, faces=faces, index=index, free=free, seams=seams
    )


def load_cut(path):
    """Import a portable cutting layout with placed grids, per-corner UV and pin weights."""
    pattern = Pattern()
    weights = []
    charts = []
    materials = []
    with np.load(path, allow_pickle=False) as data:
        for name in data["names"]:
            ids = pattern.panel(
                str(name), data[name + "r"], data[name + "p"], bool(data[name + "flip"])
            )
            faces = pattern.parts[str(name)][3] - ids.min()
            uv = data[name + "uv"]
            pin = data[name + "w"]
            if (
                uv.shape != (*ids.shape, 2)
                or pin.shape != ids.shape
                or not np.isfinite(uv).all()
            ):
                raise ValueError("Invalid chart")
            weights.extend(pin.ravel())
            charts.append(uv.reshape(-1, 2)[faces])
            materials.extend([int(data[name + "mat"])] * len(faces))
        if data["stitches"].size:
            pattern.sew(*data["stitches"].T)
    inspect_seams(pattern)
    return pattern, np.array(weights), np.vstack(charts), np.array(materials)


def save_cut(path, pattern, charts):
    """Write a non-pickle archive. charts[name] supplies uv, w and mat."""
    inspect_seams(pattern)
    a = {"stitches": np.array(sorted(pattern.stitches), int).reshape(-1, 2)}
    for n, (ids, rest, p, faces, _) in pattern.parts.items():
        a[n + "p"] = p.reshape(*ids.shape, 3)
        a[n + "r"] = rest[:, :2].reshape(*ids.shape, 2)
        a[n + "flip"] = faces[0, 0] != ids.min()
        for k in ("uv", "mat", "w"):
            a[n + k] = charts[n][k]
    np.savez_compressed(path, names=list(pattern.parts), **a)


def strain_report(pattern, points):
    """Per-cut principal engineering strains and highest row turn on a welded pose."""
    _, _, index = pattern.join(pattern.arrays()[1])
    p = np.asarray(points, float)
    if p.shape != (index.max() + 1, 3) or not np.isfinite(p).all():
        raise ValueError("Expected one welded frame")

    def basis(q):
        across = (q[1:, 1:] + q[:-1, 1:] - q[1:, :-1] - q[:-1, :-1]) * 0.5
        down = (q[1:, 1:] + q[1:, :-1] - q[:-1, 1:] - q[:-1, :-1]) * 0.5
        return np.stack([across, down], axis=-1)

    out = {}
    for n, (ids, rest, *_) in pattern.parts.items():
        q = p[index[ids]]
        flat = rest[:, :2].reshape(*ids.shape, 2)
        grad = basis(q) @ np.linalg.inv(basis(flat))
        strains = np.linalg.svd(grad, compute_uv=False) - 1
        delta = np.diff(q, axis=0)
        tangent = delta / np.maximum(
            np.linalg.norm(delta, axis=-1, keepdims=True), 1e-12
        )
        angle = np.degrees(
            np.arccos(np.clip((tangent[1:] * tangent[:-1]).sum(-1), -1, 1))
        )
        turns = np.median(angle, axis=1)
        out[n] = dict(
            stretch95=float(np.percentile(strains[..., 0], 95)),
            compression05=float(np.percentile(strains[..., 1], 5)),
            turn_deg=float(turns.max(initial=0)),
            row=int(turns.argmax() + 1) if turns.size else None,
            reversals=int((angle > 90).sum()),
        )
    return out


def blend_transition(grid, start, end, *, limit):
    """Fair an interior transition before cutting. Keep both ends and exterior rows fixed."""
    from .pattern_cut import bridge_rows

    q = np.array(grid, float, copy=True)
    if q.ndim != 3 or not 0 < start < end < len(q) - 1 or end - start < 2:
        raise ValueError("Need two neighboring rows and an interior span")
    seg = q[None, start : end + 2]
    fwd = bridge_rows(seg, q[None, start - 1], end - start)[0, :-1]
    back = bridge_rows(
        q[None, start - 1 : end + 1][:, ::-1], q[None, end + 1], end - start
    )[0, :-1][::-1]
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("Expected a positive movement limit")
    delta = (fwd[1:-1] + back[1:-1]) * 0.5 - q[start + 1 : end]
    q[start + 1 : end] += delta * np.minimum(
        1, limit / np.maximum(1e-12, np.linalg.norm(delta, axis=2, keepdims=True))
    )
    return q


def balance_seam(flat, edge, mate, *, rows, extra=0.0, distribution=None):
    """Match corresponding notch intervals in 2D and taper corrections across the panel."""
    a = np.array(flat, float, copy=True)
    if edge not in ("top", "bottom", "left", "right"):
        raise ValueError("invalid side")
    q = a if edge in ("top", "bottom") else a.swapaxes(0, 1)
    if edge in ("top", "left"):
        q = q[::-1]
    if not 0 < rows < len(q) or np.shape(mate) != q[-1].shape:
        raise ValueError("incompatible edges")
    d = np.diff(q[-1], axis=0)
    old = np.linalg.norm(d, axis=1)
    want = np.linalg.norm(np.diff(mate, axis=0), axis=1)
    w = np.ones_like(old) if distribution is None else np.asarray(distribution, float)
    if w.shape != old.shape or w.min() < 0 or w.sum() <= 0 or not np.isfinite(w).all():
        raise ValueError("invalid ease")
    want += extra * w / w.sum()
    if np.any(old <= 0) or np.any(want <= 0):
        raise ValueError("collapsed seam")
    offsets = np.vstack(([0.0, 0.0], np.cumsum(d * (want / old - 1)[:, None], axis=0)))
    u = np.linspace(0, 1, rows + 1)[1:, None, None]
    q[-rows:] += (offsets - offsets.mean(0)) * u * u * (3 - 2 * u)
    for grid in (a, a[::-1, ::-1]):
        i = grid[:-1, 1:] - grid[:-1, :-1]
        j = grid[1:, :-1] - grid[:-1, :-1]
        if np.any(i[..., 0] * j[..., 1] <= i[..., 1] * j[..., 0]):
            raise ValueError("seam adjustment inverted a panel")
    return a


def respace_notches(curve, count, *, marks=()):
    """Arc-length samples preserving specified interior notch indices in matching order."""
    from scipy.interpolate import PchipInterpolator

    v = np.asarray(curve, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1))]
    labels = np.asarray([(0, 0), *marks, (len(v) - 1, count - 1)])
    if (
        count < 2
        or labels.dtype.kind not in "iu"
        or np.any(np.diff(labels, axis=0) <= 0)
        or np.any(np.diff(s) <= 0)
        or not np.isfinite(v).all()
    ):
        raise ValueError("invalid cut notches")
    target = np.interp(np.arange(count), labels[:, 1], s[labels[:, 0]])
    return PchipInterpolator(s, v)(target)


def validate_spacing(grid, max_ratio):
    """Detect isolated jumps relative to adjacent material intervals."""
    a = np.asarray(grid, float)
    for axis in (0, 1):
        lengths = np.linalg.norm(np.diff(a, axis=axis), axis=-1)
        adjacent = np.diff(np.log(np.maximum(lengths, 1.0e-12)), axis=axis)
        if (
            not np.isfinite(lengths).all()
            or np.any(lengths < 1.0e-8)
            or np.any(abs(adjacent) > np.log(max_ratio))
        ):
            raise ValueError(f"discontinuous sampling along axis {axis}")
