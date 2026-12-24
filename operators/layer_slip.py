"""Surface sliding in material coordinates and moving-sphere cloth contact."""

import numpy as np


def slip_layer(
    driver,
    normals,
    edges,
    *,
    fps=24,
    response=0.04,
    tether=0.24,
    diffusion=0.24,
    limit=0.005,
    mobility=1.0,
):
    """Pass normal motion through. Diffuse tangential strain and bound relative slip.

    driver = TxVx3 displacement in co-rotated rest coordinates, never world positions.
    mobility zero welds to the underlying tissue. Distances are in mesh units.
    """
    d, n = np.asarray(driver, float), np.asarray(normals, float)
    e = np.asarray(edges)
    if (
        d.ndim != 3
        or not d.size
        or d.shape[-1] != 3
        or n.shape != d.shape[1:]
        or not np.isfinite(d).all()
        or not np.isfinite(n).all()
        or e.ndim != 2
        or e.shape[1] != 2
        or e.dtype.kind not in "iu"
        or (len(e) and (e.min() < 0 or e.max() >= len(n)))
        or not np.isfinite([fps, response, tether, diffusion, limit]).all()
        or min(response, fps) <= 0
        or limit < 0
        or not 0 <= tether <= 1
        or not 0 <= diffusion <= 1
    ):
        raise ValueError("Invalid driver, connectivity or compliance")
    m = np.broadcast_to(np.asarray(mobility, float), (len(n),))[:, None]
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    if (
        (norm < 1e-10).any()
        or not np.isfinite(m).all()
        or (m < 0).any()
        or (m > 1).any()
    ):
        raise ValueError("Invalid mobility or normal")
    n = n / norm
    src, dst = np.vstack([e, e[:, ::-1]]).T
    degree = np.bincount(dst, minlength=len(n))
    mix = 1 - np.exp(-1 / (fps * response))
    result = np.empty_like(d)
    for t, raw in enumerate(d):
        prior = result[t - 1] if t else raw
        next_p = prior + mix * ((1 - tether) * raw - prior)
        near = np.stack(
            [np.bincount(dst, weights=v[src], minlength=len(n)) for v in next_p.T],
            axis=1,
        )
        next_p += (
            diffusion
            * (near - degree[:, None] * next_p)
            / np.maximum(1, degree[:, None])
        )
        slip = next_p - raw
        slip -= n * np.sum(slip * n, axis=1, keepdims=True)
        result[t] = raw + slip * m * np.minimum(
            1, limit / np.maximum(1e-12, np.linalg.norm(slip, axis=1, keepdims=True))
        )
    return result


def layered_modes(modes, normals, edges, *, mobility=1.0, fps=24, rank=10):
    """Compose muscle modes, solve fascia then skin, compress back to keyed modes."""
    n = len(normals)
    if not isinstance(rank, int) or rank < 1 or not modes:
        raise ValueError("No muscle modes")
    from .soft_motion import mode_arrays

    p, w = mode_arrays(modes, n)
    used = np.flatnonzero(np.any(p != 0, axis=(0, 2)))
    d = (w.T @ p[:, used].reshape(len(modes), -1)).reshape(len(w.T), len(used), 3)
    return layered_driver(d, used, normals, edges, mobility=mobility, fps=fps, rank=rank)


def layered_driver(d, used, normals, edges, *, mobility=1.0, fps=24, rank=10):
    """Solve a dense co-rotated driver on selected vertices, returning full-size modes."""
    n = len(normals)
    used = np.asarray(used)
    d = np.asarray(d, float)
    if (used.ndim != 1 or used.dtype.kind not in 'iu' or len(np.unique(used)) != len(used)
            or np.any(used < 0) or np.any(used >= n) or d.ndim != 3
            or d.shape[1:] != (len(used), 3) or not isinstance(rank, int) or rank < 1):
        raise ValueError("Invalid tissue driver")
    if not len(used):
        raise ValueError("Empty displacement field")
    e = np.asarray(edges)
    if (
        e.ndim != 2
        or e.shape[1] != 2
        or e.dtype.kind not in "iu"
        or (len(e) and (e.min() < 0 or e.max() >= n))
    ):
        raise ValueError("Invalid edges")
    remap = np.full(n, -1)
    remap[used] = np.arange(len(used))
    e = remap[e]
    e = e[(e >= 0).all(1)]
    settings = dict(
        normals=np.asarray(normals)[used],
        edges=e,
        mobility=np.broadcast_to(mobility, (n,))[used],
        fps=fps,
    )
    fascia = slip_layer(
        d, **settings, response=0.025, tether=0.17, limit=0.003, diffusion=0.22
    )
    skin = slip_layer(
        fascia, **settings, response=0.047, tether=0.24, limit=0.004, diffusion=0.32
    )
    a = skin.reshape(len(skin), -1)
    ev, U = np.linalg.eigh(a @ a.T)
    V = U[:, np.flatnonzero(ev > 1e-18)[::-1][:rank]]
    basis = V.T @ a
    out = {}
    for i, shape in enumerate(basis):
        delta = np.zeros((n, 3), "f")
        delta[used] = shape.reshape(-1, 3)
        out[f"Skin transport {i:02d}"] = delta, V[:, i]

    def peak(x):
        return float(np.max(np.linalg.norm(x, axis=-1)))

    return out, dict(
        fascia_slip=peak(fascia - d),
        skin_slip=peak(skin - fascia),
        compression_error=peak((a - V @ basis).reshape(skin.shape)),
        rank=len(out),
    )


def sweep(start, end, old, new, *, gap=0.0, friction=0.24, passes=2):
    """Project moving vertices against linearly swept balls (center XYZ, radius).
    Contact is resolved in the obstacle frame, then tangential travel is friction limited.
    Returns endpoint positions and per-vertex normal correction accumulated in this step.
    """
    a, b = np.asarray(start, float), np.array(end, float, copy=True)
    c, d = np.asarray(old, float), np.asarray(new, float)
    if (
        a.ndim != 2
        or a.shape[1] != 3
        or a.shape != b.shape
        or c.ndim != 2
        or c.shape[1] != 4
        or c.shape != d.shape
        or (c[:, 3] < 0).any()
        or (d[:, 3] < 0).any()
        or not all(np.isfinite(v).all() for v in (a, b, c, d, gap, friction))
        or min(gap, friction) < 0
        or not isinstance(passes, int)
        or passes < 1
    ):
        raise ValueError("Invalid sweep")
    load = np.zeros(len(b))
    for k in range(passes):
        for x, y in zip(c, d):
            r0, r1 = x[3] + gap, y[3] + gap
            lo = np.minimum(x[:3], y[:3]) - max(r0, r1)
            hi = np.maximum(x[:3], y[:3]) + max(r0, r1)
            idx = np.flatnonzero(
                ((np.maximum(a, b) >= lo) & (np.minimum(a, b) <= hi)).all(axis=1)
            )
            if not len(idx):
                continue
            u = a[idx] - x[:3]
            v = b[idx] - y[:3]
            w = v - u
            dr = r1 - r0
            A = (w * w).sum(1) - dr * dr
            B = (w * u).sum(1) - r0 * dr
            C = (u * u).sum(1) - r0 * r0
            disc = B * B - A * C
            den = -B + np.sqrt(np.maximum(disc, 0))
            t = C / np.maximum(den, 1e-18)
            hit = (C >= -1e-10) & (den > 1e-12) & (disc >= 0) & (t >= -1e-6) & (t <= 1)
            inside = (v * v).sum(1) < r1 * r1
            choose = inside | hit
            if not choose.any():
                continue
            q = idx[choose]
            at = np.where(hit[:, None], u + np.maximum(0, t[:, None]) * w, v)[choose]
            size = np.linalg.norm(at, axis=1, keepdims=True)
            normal = np.where(size > 1e-10, at / np.maximum(size, 1e-10), [0, 0, 1])
            depth = np.maximum(0, r1 - (v[choose] * normal).sum(1))
            tangent = w[choose] - normal * (w[choose] * normal).sum(1, keepdims=True)
            drag = np.minimum(
                1, friction * depth / np.maximum(1e-10, np.linalg.norm(tangent, axis=1))
            )
            b[q] += depth[:, None] * normal - drag[:, None] * tangent
            load[q] += depth
    return b, load


def moving_contact(spheres, *, gap=0.003, friction=0.22, passes=2):
    """Callback for guided_cloth.drape's swept_contact hook."""
    c = np.asarray(spheres, float)
    if (
        c.ndim != 3
        or not len(c)
        or c.shape[2] != 4
        or not np.isfinite(c).all()
        or (c[:, :, 3] < 0).any()
    ):
        raise ValueError("Invalid proxy sequence")

    def at(t):
        if not 0 <= t <= len(c) - 1:
            raise ValueError("Missing proxy frame")
        i = int(t)
        return c[i] + (t - i) * (c[min(i + 1, len(c) - 1)] - c[i])

    def step(t0, t1, a, b):
        q, w = sweep(a, b, at(t0), at(t1), gap=gap, friction=friction, passes=passes)
        step.peak = max(step.peak, float(np.max(w, initial=0)))
        step.active += int((w > 1e-8).sum())
        return q

    step.peak = 0.0
    step.active = 0
    return step
