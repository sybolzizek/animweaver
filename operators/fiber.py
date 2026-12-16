"""Static fiber grooming in caller units. No Blender or hairstyle dependency."""

import numpy as np
from .freeform import unit
from .distribution import scatter


def follicles(vertices, faces, normals, count, density=1.0, seed=0):
    """Sample area-weighted roots with interpolated normals and persistent bindings."""
    if not isinstance(count, int) or count < 1:
        raise ValueError("Expected a positive root count")
    roots, ids, bary = scatter(vertices, faces, count, density, seed)
    n = np.asarray(normals, float)[np.asarray(faces)[ids]]
    return roots, unit(np.einsum("ij,ijk->ik", bary, n)), ids, bary


def _pressure(points, cell):
    # Smooth particle density before taking its negative gradient.
    x = (points - points.min(0)) / cell + 3
    shape = tuple(np.ceil(x.max(0) + 4).astype(int))
    if np.prod(shape, dtype=float) > 8_000_000:
        raise ValueError("Increase density cell size")
    index = x.astype(int)
    f = x - index
    rho = np.zeros(shape)
    corners = []
    for bits in np.ndindex(2, 2, 2):
        key = tuple((index + bits).T)
        w = np.where(bits, f, 1 - f).prod(1)
        np.add.at(rho, key, w)
        corners.append((key, w))
    for axis in range(3):
        rho = (np.roll(rho, 1, axis) + 2 * rho + np.roll(rho, -1, axis)) * 0.25
    grad = np.gradient(np.log1p(rho))
    push = np.zeros_like(points)
    for key, w in corners:
        for axis in range(3):
            push[:, axis] -= grad[axis][key] * w
    return push


def grow(
    roots,
    normals,
    flow,
    lengths,
    *,
    lift=0.0,
    steps=24,
    persistence=4.0,
    gravity=(0, 0, 0),
    curl=None,
    project=None,
    clearance=0.0,
    friction=0.0,
    cell=None,
    pressure=0.0,
    passes=2,
):
    """March fixed-length segments, then relax bending, packing and contact.

    flow(x,t) supplies desired directions. curl(x,t) adds local rest variation.
    persistence is a length, gravity a directional bias per unit arc length.
    project(x) supplies nearest positions and exterior normals. Friction damps
    tangential relaxation at contacts. Pressure is a continuum approximation.
    Returns points and diagnostics, including residual segment strain.
    """
    p = np.asarray(roots, float)
    if p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all():
        raise ValueError("Expected finite Nx3 roots")

    def column(v):
        a = np.broadcast_to(np.asarray(v, float), (len(p),))[:, None]
        if not np.isfinite(a).all():
            raise ValueError("Non-finite attribute")
        return a

    if (
        not isinstance(steps, int)
        or steps < 2
        or not isinstance(passes, int)
        or passes < 0
    ):
        raise ValueError("Invalid resolution")
    ds = column(lengths) / steps
    bend = column(persistence)
    angle = column(lift)
    gap = column(clearance)
    if (
        np.any(ds <= 0)
        or np.any(bend <= 0)
        or np.any(gap < 0)
        or not 0 <= friction <= 1
        or not np.isfinite(pressure)
        or pressure < 0
        or (pressure and (cell is None or not np.isfinite(cell) or cell <= 0))
    ):
        raise ValueError("Invalid fiber parameters")
    n = unit(np.broadcast_to(normals, p.shape))
    g = np.broadcast_to(np.asarray(gravity, float), p.shape)

    def desired(x, t):
        d = np.broadcast_to(flow(x, t), p.shape)
        if curl is not None:
            d = d + curl(x, t)
        return unit(d)

    d = desired(p, 0.0)
    tangent = unit(d - (d * n).sum(1, keepdims=True) * n)
    direction = tangent * np.cos(angle) + n * np.sin(angle)
    alpha = 1 - np.exp(-ds / bend)
    result = [p]
    for i in range(steps):
        if i:
            d = desired(result[-1], i / steps) + g * ds * i
            direction = unit((1 - alpha) * direction + alpha * d)
        tip = result[-1] + ds * direction
        if project is not None:
            near, axis = project(tip.copy())
            axis = unit(np.broadcast_to(axis, p.shape))
            h = ((tip - near) * axis).sum(1, keepdims=True)
            tip += np.maximum(0, gap - h) * axis
            direction = unit(tip - result[-1])
        result.append(tip)
    rest = np.stack(result, 1)
    q = rest.copy()
    contacts = 0
    for iteration in range(passes + 1):
        old = q.copy()
        if iteration:
            # Smooth displacement from rest, preserving natural curvature.
            delta = q - rest
            q[:, 1:-1] += (delta[:, :-2] + delta[:, 2:] - 2 * delta[:, 1:-1]) * 0.35
            if pressure:
                points = q[:, 1:].reshape(-1, 3)
                q[:, 1:] += (
                    pressure
                    * ds[:, None]
                    * _pressure(points, cell).reshape(q[:, 1:].shape)
                )
            for parity in (0, 1, 0, 1):
                left = q[:, parity:-1:2]
                right = q[:, parity + 1 :: 2]
                edge = right - left
                adjust = 0.5 * (edge - ds[:, None] * unit(edge))
                right -= adjust
                if parity:
                    left += adjust
                else:
                    left[:, 1:] += adjust[:, 1:]
                    right[:, 0] -= adjust[:, 0]
        if project is not None:
            points = q[:, 1:].reshape(-1, 3)
            near, axis = project(points.copy())
            axis = unit(np.broadcast_to(axis, points.shape))
            depth = np.repeat(gap[:, 0], steps) - ((points - near) * axis).sum(1)
            hit = depth > 0
            contacts = int(hit.sum())
            shift = points - old[:, 1:].reshape(-1, 3)
            slide = shift - (shift * axis).sum(1, keepdims=True) * axis
            points[hit] += depth[hit, None] * axis[hit] - friction * slide[hit]
            q[:, 1:] = points.reshape(q[:, 1:].shape)
    if not np.isfinite(q).all():
        raise ValueError("Non-finite fiber result")
    strain = np.abs(np.linalg.norm(np.diff(q, axis=1), axis=2) / ds - 1)
    worst = np.unravel_index(strain.argmax(), strain.shape)
    return q, dict(
        worst_fiber=int(worst[0]),
        worst_segment=int(worst[1]),
        contacts=contacts,
        p95_strain=float(np.percentile(strain, 95)),
        max_strain=float(strain.max()),
    )


def local_clumps(paths, guides, *, radius, strength=0.5, windows=4, alignment=0.55):
    """Blend overlapping local guide assignments in the transverse plane."""
    from .distribution import clump

    p, g = np.asarray(paths, float), np.asarray(guides, float)
    if (
        p.ndim != 3
        or p.shape[-1] != 3
        or p.shape[1] < 3
        or not len(p)
        or g.ndim != 3
        or not len(g)
        or g.shape[1:] != p.shape[1:]
        or not isinstance(windows, int)
        or not 1 <= windows <= p.shape[1]
        or not np.isfinite(radius)
        or radius <= 0
        or not -1 <= alignment < 1
    ):
        raise ValueError("Invalid clump support")
    w = np.broadcast_to(strength, p.shape[:2])
    if not np.isfinite(w).all() or np.any((w < 0) | (w > 1)):
        raise ValueError("Invalid clump strength")
    a = unit(np.gradient(p, axis=1))
    b = unit(np.gradient(g, axis=1))
    t = np.linspace(0, 1, p.shape[1])
    result = p.copy()
    for j in range(windows):
        center = (j + 0.5) / windows
        k = round(center * (len(t) - 1))
        weight = 0.5 + 0.5 * np.cos(np.pi * np.minimum(1, abs(t - center) * windows))
        parent = np.empty(len(p), int)
        for start in range(0, len(p), 256):
            s = slice(start, start + 256)
            delta = p[s, k, None] - g[:, k]
            cosine = a[s, k] @ b[:, k].T
            cost = np.sum(delta**2, axis=2) / radius**2 + 1 - cosine
            cost[cosine <= alignment] = np.inf
            parent[s] = np.argmin(cost, axis=1)
        diff = g[parent] - p
        distance = np.linalg.norm(diff, axis=2)
        cosine = (a * b[parent]).sum(2)
        falloff = np.clip((cosine - alignment) / (1 - alignment), 0, 1)
        alpha = w * weight * falloff * np.maximum(0, 1 - (distance / radius) ** 2) ** 2
        move = clump(p, g, parent, alpha) - p
        result += move - (move * a).sum(2, keepdims=True) * a
    return result


def curl_layers(paths, layers, *, envelope=1.0, seed=0):
    """Spatially coherent transverse waves. Layers are (wavelength, amplitude, correlation length)."""
    p = np.asarray(paths, float)
    if p.ndim != 3 or p.shape[1] < 2 or p.shape[-1] != 3 or not np.isfinite(p).all():
        raise ValueError("Expected finite NxKx3 paths")
    rng = np.random.default_rng(seed)
    tangent = unit(np.gradient(p, axis=1))
    s = np.linalg.norm(np.diff(p, axis=1), axis=2).cumsum(1)
    arc = np.pad(s, ((0, 0), (1, 0)))
    shift = np.zeros_like(p)
    for wavelength, amplitude, span in layers:
        if (
            min(wavelength, span) <= 0
            or not np.isfinite([wavelength, amplitude, span]).all()
        ):
            raise ValueError("Invalid wavelength, amplitude or correlation length")
        axis = unit(rng.normal(size=(2, 3)))
        phase = 2 * np.pi * arc / wavelength
        # Nearby roots share phases. Different wavelengths use independent axes.
        offset = (p[:, 0] @ axis.T) / span + rng.uniform(0, 2 * np.pi, 2)
        shift += amplitude * (np.sin(phase[..., None] + offset[:, None, :]) @ axis)
    shift -= (shift * tangent).sum(2, keepdims=True) * tangent
    e = np.broadcast_to(envelope, p.shape[:2])
    if not np.isfinite(e).all():
        raise ValueError("Invalid envelope")
    shift[:, 0] = 0
    return p + shift * e[..., None]
