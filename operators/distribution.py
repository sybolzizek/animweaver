"""Directional interpolation, weighted surface samples and curve hierarchies."""

import numpy as np
from .freeform import unit, frame


def scatter(vertices, faces, count, density=1.0, seed=0):
    """Return positions, source triangle indices and barycentric coordinates."""
    tri = np.asarray(vertices, float)[np.asarray(faces, int)]
    a, b, c = tri.transpose(1, 0, 2)
    weight = np.linalg.norm(np.cross(b - a, c - a), axis=1) * np.broadcast_to(
        density, len(a)
    )
    if np.any(weight < 0) or not np.isfinite(weight).all() or weight.sum() <= 0:
        raise ValueError("Expected nonnegative density on nonempty area")
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(a), count, p=weight / weight.sum())
    u, v = rng.random((2, count))
    r = np.sqrt(u)
    bary = np.stack([1 - r, r * (1 - v), r * v], 1)
    return np.einsum("ij,ijk->ik", bary, tri[ids]), ids, bary


def directions(points, vectors, radius):
    """Gaussian interpolation of oriented vector samples in arbitrary dimensions."""
    sites = np.asarray(points, float)
    axes = unit(vectors)
    if len(sites) != len(axes) or radius <= 0:
        raise ValueError("invalid field samples")

    def evaluate(p):
        q = np.asarray(p, float)
        blocks = []
        for start in range(0, q.size // q.shape[-1], 1024):
            x = q.reshape(-1, q.shape[-1])[start : start + 1024]
            d = ((x[:, None] - sites) ** 2).sum(-1)
            weights = np.exp((d.min(1, keepdims=True) - d) / (2 * radius**2))
            blocks.append(unit(weights @ axes))
        return np.concatenate(blocks).reshape(*q.shape[:-1], axes.shape[-1])

    return evaluate


def trace(roots, field, length, steps=32, project=None):
    """Midpoint integration with a progress-dependent field and optional constraint."""
    if steps < 1:
        raise ValueError("positive step count required")
    p = np.array(roots, float)
    result = [p]
    ds = np.broadcast_to(length, len(p))[:, None] / steps
    for i in range(steps):
        mid = p + 0.5 * ds * unit(field(p, i / steps))
        p = p + ds * unit(field(mid, (i + 0.5) / steps))
        if project is not None:
            p = project(p, (i + 1) / steps)
        result.append(p)
    return np.stack(result, 1)


def branch(
    paths, count, spread, seed=0, shorten=0.0, wave=0.0, twist=0.0, envelope=1.0
):
    """Offsets in transported local frames. Parent indices allow attributes to propagate."""
    paths = np.asarray(paths, float)
    n, k, _ = paths.shape
    if count < 1 or spread < 0 or not 0 <= shorten < 1:
        raise ValueError("invalid branching")
    parent = np.repeat(np.arange(n), count)
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, k)
    basis = np.asarray([frame(p, twist=twist * t) for p in paths])
    out = np.empty((len(parent), k, 3), "f")
    for i in range(0, len(parent), 2048):
        ids = parent[i : i + 2048]
        m = len(ids)
        angle = rng.uniform(0, 2 * np.pi, (m, 1))
        rho = np.sqrt(rng.random((m, 1))) * spread * np.broadcast_to(envelope, k)
        angle = angle + wave * np.sin(2 * np.pi * t + rng.uniform(0, 2 * np.pi, (m, 1)))
        q = paths[ids] + rho[..., None] * (
            np.cos(angle)[..., None] * basis[ids, 0]
            + np.sin(angle)[..., None] * basis[ids, 1]
        )
        u = t * (k - 1) * (1 - shorten * rng.random((m, 1)))
        j = np.minimum(u.astype(int), k - 2)
        rows = np.arange(m)[:, None]
        out[i : i + m] = q[rows, j] + (u - j)[..., None] * (q[rows, j + 1] - q[rows, j])
    return out, parent


def coverage(probes, paths, radius):
    """Signed distance to the union of constant-radius polyline tubes per probe."""
    p = np.asarray(probes, float)
    lines = np.asarray(paths, float)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or lines.ndim != 3
        or lines.shape[2] != 3
        or not len(lines)
        or lines.shape[1] < 2
    ):
        raise ValueError("expected Nx3 probes and MxKx3 paths with K >= 2")
    r = np.broadcast_to(radius, len(lines))
    if np.any(r < 0) or not all(np.isfinite(a).all() for a in (p, lines, r)):
        raise ValueError("expected finite inputs and nonnegative radii")
    a = lines[:, :-1].reshape(-1, 3)
    d = np.diff(lines, axis=1).reshape(-1, 3)
    rr = np.repeat(r, lines.shape[1] - 1)
    dd = (d * d).sum(1)
    dd[dd == 0] = 1
    result = np.full(len(p), np.inf)
    for i in range(0, len(p), 64):
        b = result[i : i + 64]
        for j in range(0, len(a), 2048):
            sl = slice(j, j + 2048)
            delta = p[i : i + 64, None] - a[sl]
            t = np.clip(np.einsum("ijk,jk->ij", delta, d[sl]) / dd[sl], 0, 1)
            distance = np.linalg.norm(delta - t[..., None] * d[sl], axis=-1) - rr[sl]
            np.minimum(b, distance.min(1), out=b)
    return result


def multiscale(vertices, faces, layers, seed=0):
    """Yield stratified (points, face IDs, barycentrics) per (count, density) layer."""
    tri = np.asarray(vertices, float)[np.asarray(faces, int)]
    a, b, c = tri.transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    for stream, (count, density) in zip(
        np.random.SeedSequence(seed).spawn(len(layers)), layers
    ):
        rng = np.random.default_rng(stream)
        w = area * np.broadcast_to(density, len(area))
        if count < 1 or not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("invalid layer count or mass")
        cdf = w.cumsum()
        ids = np.searchsorted(
            cdf, (np.arange(count) + rng.random(count)) * cdf[-1] / count, side="right"
        )
        rng.shuffle(ids)
        u, v = rng.random((2, count))
        r = np.sqrt(u)
        bary = np.stack([1 - r, r * (1 - v), r * v], 1)
        yield np.einsum("ij,ijk->ik", bary, tri[ids]), ids, bary


def constrain(paths, distance_normal, lower, upper, pin=True, iterations=2):
    """Project into a signed distance band. Callback takes flattened XYZ positions."""
    p = np.array(paths, float)
    lo, hi = [np.broadcast_to(b, p.shape[:-1]).reshape(-1) for b in (lower, upper)]
    if np.any(lo > hi) or iterations < 1:
        raise ValueError("invalid distance band")
    q = p.reshape(-1, 3)
    for _ in range(iterations):
        d, n = distance_normal(q)
        d = np.asarray(d).reshape(len(q))
        q += (np.clip(d, lo, hi) - d)[:, None] * unit(n)
        if pin:
            p[:, 0] = np.asarray(paths)[:, 0]
    return p


def interact(
    paths, spacing, reach, cohesion=0.08, repel=0.5, iterations=2, mobility=1.0
):
    """Relax neighbouring curves at matching progress. Requires scipy. Roots fixed."""
    from scipy.spatial import cKDTree

    if not 0 < spacing < reach or min(cohesion, repel) < 0 or iterations < 1:
        raise ValueError("invalid interaction range or strength")
    p = np.array(paths, float)
    speed = np.broadcast_to(mobility, p.shape[:2])
    for _ in range(iterations):
        delta = np.zeros_like(p)
        for k in range(1, p.shape[1]):
            q = p[:, k]
            i, j = cKDTree(q).query_pairs(reach, output_type="ndarray").T
            diff = q[j] - q[i]
            d = np.linalg.norm(diff, axis=1)
            axis = diff / np.maximum(d[:, None], 1e-10)
            axis[d == 0] = [1, 0, 0]
            strength = (d - spacing) * np.where(
                d < spacing, repel, cohesion * (reach - d) / (reach - spacing)
            )
            push = axis * strength[:, None] * 0.5
            np.add.at(delta[:, k], i, push)
            np.add.at(delta[:, k], j, -push)
            delta[:, k] /= np.maximum(1, np.bincount(np.r_[i, j], minlength=len(q)))[
                :, None
            ]
        delta[:, 1:-1] = (
            0.25 * delta[:, :-2] + 0.5 * delta[:, 1:-1] + 0.25 * delta[:, 2:]
        )
        p += delta * speed[..., None]
    return p


def clump(paths, guides, parent, strength):
    """Blend with indexed guides at matching sample progress, preserving roots."""
    p, g = np.asarray(paths, float), np.asarray(guides, float)
    ids = np.asarray(parent)
    if (
        p.ndim != 3
        or g.ndim != 3
        or g.shape[1:] != p.shape[1:]
        or ids.shape != (len(p),)
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any(ids >= len(g))
    ):
        raise ValueError("invalid guide mapping")
    w = np.broadcast_to(strength, p.shape[:2])
    if not np.isfinite(w).all() or np.any((w < 0) | (w > 1)):
        raise ValueError("invalid strength")
    result = p + (g[ids] - p) * w[..., None]
    result[:, 0] = p[:, 0]
    return result


def perturb(paths, amplitude, frequency, seed=0, envelope=1.0, axis=None):
    """Band-limited offsets along transported axes. Frequencies in cycles per path."""
    p = np.asarray(paths, float)
    f = np.atleast_1d(frequency)
    if f.ndim != 1 or not len(f) or np.any(f <= 0) or not np.isfinite(f).all():
        raise ValueError("expected positive frequencies")
    n, k, _ = p.shape
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, k)
    a = np.broadcast_to(amplitude, (n, 2))
    env = np.broadcast_to(envelope, (n, k))
    q = p.copy()
    for i, line in enumerate(p):
        basis = np.stack(frame(line, axis))
        phase = rng.uniform(0, 2 * np.pi, (2, len(f), 1))
        waves = np.sin(phase + 2 * np.pi * f[:, None] * t).mean(1)
        q[i] += env[i, :, None] * ((waves * a[i, :, None])[..., None] * basis).sum(0)
    q[:, 0] = p[:, 0]
    return q
