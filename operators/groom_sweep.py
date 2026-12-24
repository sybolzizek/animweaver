"""Directional rest grooming of registered fiber groups, preserving roots and attributes."""

import numpy as np
from .groom_finish import read_uniform


def redirect(ob, *, width, sweep, clearance, flare, part_bias):
    """Use normalized crown, exposed temple and free-end fields in Z-up scalp space."""
    p, r = read_uniform(ob)
    roots = p[:, 0].copy()

    def ramp(a, b, x):
        u = np.clip((x - a) / (b - a), 0, 1)
        return u * u * (3 - 2 * u)

    for begin in range(0, len(p), 2500):
        v = p[begin : begin + 2500]
        rad = r[begin : begin + 2500]
        x, y, z = (v / width).transpose(2, 0, 1)
        dist = (
            np.cumsum(np.linalg.norm(np.diff(v, axis=1, prepend=v[:, :1]), axis=2), 1)
            / width
        )
        free = ramp(0, 0.41, dist)
        face = ramp(0.96, -0.22, y)
        crown = ramp(0.55, 1.14, z)
        side = np.tanh(x * 5)
        # Bundle phase is a continuous function on the scalp. Roots on
        # opposite sides of a part must not be forced to mirror one another.
        root = v[:, :1] / width
        rx, ry, rz = root.transpose(2, 0, 1)
        phase = 13 * rx + 8 * ry + 5 * rz
        group = np.sin(phase) * 0.54 + 0.46 * np.sin(phase * 2.32)
        comb = free * face * crown
        # Move tangentially along the fitted crown. A lateral translation
        # alone would pinch the part into a ridge above the temple.
        pivot = np.array([0, 0.63, 0.18], dtype="f")
        shell = v / width - pivot
        radius = np.maximum(0.01, np.linalg.norm(shell, axis=2))
        shell[:, :, 0] += (
            comb * sweep * (1 + 0.25 * group) * (1 - ramp(0.42, 1.12, abs(x)))
        )
        shell[:, :, 1] += comb * clearance * (1.25 + part_bias * side)
        lift = (
            clearance * comb * (0.38 + 0.26 * group - 0.3 * side) * ramp(1.54, 1.12, z)
        )
        ratio = (radius + lift) / np.maximum(0.01, np.linalg.norm(shell, axis=2))
        moved = width * (pivot + shell * ratio[:, :, None])
        v[comb > 0] = moved[comb > 0]
        temple = free * face * ramp(0.31, 0.73, abs(x)) * (1 - 0.76 * crown)
        v[:, :, 1] += width * temple * (0.15 + part_bias * side * 0.32 + 0.19 * group)
        v[:, :, 0] += width * temple * side * (0.06 + 0.044 * group)
        # Relax the outer contour in coherent locks. Keep tips off the neck.
        lower = free * ramp(0.52, -1.34, z)
        end = ramp(0.44, 1, dist / np.maximum(0.001, dist[:, -1:]))
        v[:, :, 0] += (
            width
            * side
            * lower
            * flare
            * (end * (0.68 + group) + 0.24 * np.sin(phase + dist * 4))
        )
        v[:, :, 1] += width * lower * flare * (0.85 * group + 0.45) * end
        v[:, :, 2] += width * lower * flare * (group - 0.7) * end
        rad *= np.clip(0.87 + 0.20 * group + 0.09 * side, 0.42, 1.14)
    if not np.array_equal(p[:, 0], roots):
        raise ValueError("Root drift")
    ob.data.attributes["position"].data.foreach_set("vector", p.ravel())
    ob.data.attributes["radius"].data.foreach_set("value", r.ravel())
    ob.data.update_tag()


def face_locks(obj, collection, *, width, drape, flow):
    """Recomb dense leading fibers into loose, tapered cheek locks.
    The existing groom determines attachment, length, side and bundle phase.
    """
    from .portrait_relief import add_strands

    p, r = read_uniform(obj)
    root = p[:, 0] / width
    ids = np.flatnonzero(
        (root[:, 1] < 0.24)
        & (root[:, 2] > 0.65)
        & (np.abs(root[:, 0]) > 0.19)
        & (np.abs(root[:, 0]) < 0.76)
    )
    if not len(ids):
        raise ValueError("No front follicles in the selected scalp frame")
    v = p[ids].copy()
    u = np.linspace(0, 1, v.shape[1])[None, :]
    x, y, z = root[ids].T[:, :, None]
    phase = np.sin(17 * x + 9 * y) + 0.5 * np.sin(22 * z - 10 * x)
    side = np.sign(x)
    pick = np.clip(0.5 + 0.31 * phase + 0.26 * flow * side, 0.18, 1)
    # Map normalized arc length down the original silhouette. Overshoot
    # through the ear is avoided by taking the outermost temple first.
    t = np.clip(u * (0.67 + 0.13 * phase), 0, 1) * (v.shape[1] - 1)
    i = np.minimum(t.astype(int), v.shape[1] - 2)
    ix = np.arange(len(v))[:, None]
    out = v[ix, i] * (1 - t + i)[:, :, None] + v[ix, i + 1] * (t - i)[:, :, None]
    blend = (u * (2 - u)) ** 0.79
    sidewall = np.maximum(0.73, np.abs(out[:, :, 0] / width))
    out[:, :, 0] += (
        width * blend * (side * sidewall - out[:, :, 0] / width + 0.049 * phase)
    )
    out[:, :, 1] += (
        width * blend * pick * (-0.43 + 0.24 * u + 0.09 * phase - out[:, :, 1] / width)
    )
    out[:, :, 2] -= width * blend * drape * (0.72 + 0.25 * phase)
    thickness = r[ids] * (1 - u) ** 0.42 * (0.62 + 0.44 * pick)
    locks = add_strands(
        "Leading locks", out, thickness, obj.active_material, collection
    )
    locks.parent = obj.parent
    locks.parent_type = obj.parent_type
    locks.parent_bone = obj.parent_bone
    locks.matrix_parent_inverse = obj.matrix_parent_inverse.copy()
    locks.matrix_basis = obj.matrix_basis.copy()
    return locks


def weather_layer(
    ob, collection, *, center, scale, wet=0.74, flow=(0, 0.26, 0.04), seed=46
):
    """Reseed silhouetted clumps from existing curves, sharing their root transform."""
    from .rain_groom import rain_groom
    from .hair_locks import lock_bundle
    from .portrait_relief import add_strands

    p, r = read_uniform(ob)
    t = np.linspace(0, 1, p.shape[1])
    c = np.array(center)
    # Prefer outer paths, stratified by both root and temple crossing.
    rank = np.linalg.norm((p[:, 6:23] - c) / scale, axis=2).mean(1)
    ids = np.argsort(-rank)
    ids = ids[
        (p[ids, 0, 1] < c[1] + scale * 0.52) & (p[ids, 0, 2] > c[2] + scale * 0.35)
    ]
    cells = np.floor((p[ids][:, [0, 14]] - c) / (scale * 0.195)).reshape(len(ids), 6)
    _, ii = np.unique(cells, axis=0, return_index=True)
    rng = np.random.default_rng(seed)
    paths = []
    radii = []
    for j, i in enumerate(ids[ii]):
        v = p[i].copy()
        d = v - c
        normal = d / np.maximum(1e-6, np.linalg.norm(d, axis=1)[:, None])
        advance = np.minimum(1, t * 6)
        lift = rng.uniform(0.024, 0.112)
        v += scale * normal * (lift * advance * (1 - 0.7 * t))[:, None]
        if d[0, 1] < -0.48 * scale:
            v[:, 1] -= scale * rng.uniform(0.12, 0.41) * advance * (1 - 0.24 * t)
            v[:, 2] -= scale * rng.uniform(0.06, 0.26) * t
        v[:, 0] += np.sign(v[-1, 0] - c[0]) * scale * rng.uniform(0.04, 0.33) * t**3
        v[:, 2] += scale * rng.uniform(-0.21, 0.15) * t**2
        count = int(rng.integers(9, 32))
        bundle = lock_bundle(
            v,
            count,
            scale * rng.uniform(0.016, 0.052),
            clusters=3,
            seed=seed + j,
            root_radius=scale * 0.00072,
            tip_ratio=0.12,
            flyaway=0.17,
            tip_spread=0.10,
            waves=((0.78 * scale, 0.011 * scale, 0.052 * scale),),
            wave_start=0.23,
        )
        paths.append(bundle["paths"])
        radii.append(bundle["radii"])
    q = rain_groom(
        np.concatenate(paths), seed=seed, wind=flow, wet=wet, radius=scale * 0.027
    )
    layer = add_strands(
        "Outer wet locks",
        q,
        np.concatenate(radii),
        ob.active_material.copy(),
        collection,
    )
    layer.parent = ob.parent
    layer.parent_type = ob.parent_type
    layer.parent_bone = ob.parent_bone
    layer.matrix_parent_inverse = ob.matrix_parent_inverse.copy()
    layer.matrix_basis = ob.matrix_basis.copy()
    return layer


def wet_response(
    obj,
    matrices,
    *,
    width=0.18,
    wet=0.65,
    strand_scale=0.78,
    freedom=1.0,
    start=1,
    seed=97,
    local_anchor=None,
):
    """Cluster in physical units before a dynamic tip pass, just before cloth contact."""
    from .rain_groom import rain_groom
    from .moving_panels import delayed_tips, inertial_offsets

    p, r = read_uniform(obj)
    matrices = np.asarray(matrices, float)
    unit = np.cbrt(np.abs(np.linalg.det(matrices[0, :3, :3])))
    if unit <= 1.0e-7 or min(width, strand_scale) <= 0:
        raise ValueError("Invalid strand scale")
    key = matrices[:, :3, 3].copy()
    if local_anchor is not None:
        key += matrices[:, :3, :3] @ np.asarray(local_anchor)
    else:
        key += matrices[:, :3, :3] @ np.median(p[:, 0], axis=0)
    offsets = inertial_offsets(key, limit=width * 0.34) * freedom
    local = np.einsum("nij,nj->ni", np.linalg.inv(matrices[:, :3, :3]), offsets)
    roots = p[:, 0].copy()
    # Group complete paths even when they are not contiguous in the asset.
    p = rain_groom(
        p, seed=seed, wind=(0.0, 0.0, 0.0), radius=width * 0.052 / unit, wet=wet
    )
    p[:, 0] = roots
    rng = np.random.default_rng(seed)
    r *= strand_scale * rng.uniform(0.66, 1.21, (len(p), 1))
    r *= 1.0 - 0.38 * np.linspace(0, 1, p.shape[1]) ** 3
    obj.data.attributes["position"].data.foreach_set(
        "vector", np.ascontiguousarray(p, "f").ravel()
    )
    obj.data.attributes["radius"].data.foreach_set("value", r.ravel())
    obj.data.update_tag()
    delayed_tips(obj, local, start=start, power=2.32)
    if obj.modifiers.get("Surface support"):
        obj.modifiers.move(
            len(obj.modifiers) - 1, obj.modifiers.find("Surface support")
        )
    return np.linalg.norm(offsets, axis=1).max()


def rake_paths(points, radii, unit, *, spacing=0.012, amplitude=0.005, seed=0):
    """Split a broad sheet into irregular wet ribbons in its transported frame.

    Correlate the lay and the lengths by follicles and by the strand midpoint.
    Coordinates are native, spacing and amplitude are in metres. Roots are fixed.
    """
    p = np.array(points, "f", copy=True)
    r = np.array(radii, "f", copy=True)
    if (
        p.ndim != 3
        or p.shape[-1] != 3
        or p.shape[1] < 3
        or r.shape != p.shape[:2]
        or not np.isfinite(p).all()
        or not np.isfinite(r).all()
        or np.any(r < 0)
        or min(unit, spacing) <= 0
        or amplitude < 0
    ):
        raise ValueError("Need finite uniform paths with nonnegative widths")
    rng = np.random.default_rng(seed)
    n, k = p.shape[:2]
    t = np.linspace(0, 1, k, dtype="f")[None]
    length = np.linalg.norm(np.diff(p, axis=1), axis=-1).sum(1) * unit
    key = (0.38 * p[:, 0] + 0.62 * p[:, k // 2]) * unit / spacing
    # A continuous phase field avoids visible grid boundaries.
    axes = rng.normal(size=(3, 4))
    axes /= np.linalg.norm(axes, axis=0)
    field = np.sin(key @ axes * np.pi + rng.uniform(-np.pi, np.pi, (1, 4))).astype("f")
    phase = (field[:, 0] + field[:, 1])[:, None]
    energy = np.minimum(1.0, length[:, None] / (0.55 * spacing * 10))
    speed = np.clip(
        1.0 - 0.034 * (field[:, 2:3] + 1.0) + rng.normal(0, 0.029, (n, 1)), 0.857, 1.049
    )
    q = (k - 1) * t * (1 + (speed - 1) * t)
    left = np.minimum(q.astype(int), k - 2)
    rows = np.arange(n)[:, None]
    out = p[rows, left] + (q - left)[:, :, None] * (p[rows, left + 1] - p[rows, left])
    tangent = np.gradient(p, axis=1)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=2, keepdims=True), 1.0e-6)
    sideways = np.cross(tangent, np.array([0, 0, 1], "f"))
    fall = np.cross(tangent, np.array([0, 1, 0], "f"))
    # At the temples the most important separation is across the hanging fall.
    stroke = (
        0.58 * np.sin(5.8 * t + phase)
        + 0.24 * field[:, 2:3]
        + 0.28 * np.sin(12.6 * t + phase * 2)
    )
    wave = 0.53 * np.cos(7.9 * t + phase) + 0.52 * field[:, 3:4]
    wind = t**1.35 * energy * np.minimum(amplitude, length[:, None] * 0.04) / unit
    out += wind[:, :, None] * (stroke[:, :, None] * sideways + wave[:, :, None] * fall)
    r *= np.clip(
        0.92 + 0.18 * field[:, 2:3] + rng.normal(0, 0.095, (n, 1)), 0.54, 1.22
    ) * (1 - 0.58 * t**4)
    return out.astype("f"), r


def retrack(
    obj,
    matrices,
    start,
    *,
    fps=24,
    seed=27,
    amplitude=0.006,
    freedom=1.0,
    frequency=3.0,
    spacing=0.012,
    restyle=True,
):
    """Rebind an existing groom after a change to the carrier's performance."""
    from .moving_panels import delayed_tips, inertial_offsets

    m = np.asarray(matrices, dtype=float)
    unit = np.cbrt(abs(np.linalg.det(m[0, :3, :3])))
    p, r = read_uniform(obj)
    if restyle:
        p, r = rake_paths(p, r, unit, seed=seed, spacing=spacing, amplitude=amplitude)
    anchor = np.median(p[:, 0], axis=0)
    x = m[:, :3, 3] + m[:, :3, :3] @ anchor
    limit = np.clip(
        np.median(np.linalg.norm(p[:, -1] - p[:, 0], axis=1)) * unit * 0.265,
        0.007,
        0.065,
    )
    delta = (
        inertial_offsets(
            x,
            frequency=frequency,
            damping=0.73,
            inertia=0.24,
            drag=0.028,
            limit=limit,
            fps=fps,
        )
        * freedom
    )
    local = np.einsum("nij,nj->ni", np.linalg.inv(m[:, :3, :3]), delta)
    obj.data.attributes["position"].data.foreach_set("vector", p.ravel())
    obj.data.attributes["radius"].data.foreach_set("value", r.ravel())
    obj.data.update_tag()
    old = obj.modifiers.get("Tip follow-through")
    if old:
        obj.modifiers.remove(old)
    delayed_tips(obj, local, start=start, power=2.14)
    if obj.modifiers.get("Surface support"):
        obj.modifiers.move(
            len(obj.modifiers) - 1, obj.modifiers.find("Surface support")
        )
    return dict(locks=len(p), lag=float(np.linalg.norm(delta, axis=1).max()))


def feather_tips(points, radii, unit, *, trim=0.09, spread=0.09, drift=0.006, seed=0):
    """Cut a layered fringe by arclength, with a continuous lay across guide boundaries.

    Use a shared phase in local metric space for all colour layers; independent
    falloff for fine escaped fibres. Preserve roots, sample counts and bindings.
    """
    p = np.asarray(points, float)
    r = np.asarray(radii, float)
    if (
        p.ndim != 3
        or p.shape[2] != 3
        or p.shape[1] < 4
        or r.shape != p.shape[:2]
        or not np.isfinite([unit, trim, spread, drift]).all()
        or unit <= 0
        or min(trim, spread, drift) < 0
        or not np.isfinite(p).all()
        or np.any(r < 0)
        or not np.isfinite(r).all()
    ):
        raise ValueError("Invalid hair or cut dimensions")
    n, k = r.shape
    rng = np.random.default_rng(seed)
    s = np.linalg.norm(np.diff(p, axis=1), axis=2).cumsum(1)
    length = s[:, -1:]
    s = np.column_stack((np.zeros(n), s / np.maximum(length, 1e-10)))
    rail = p[:, int((k - 1) * 0.71)] * unit
    a = rail @ np.array((0.89, 0.44, 0.19)) * 277
    b = rail @ np.array((-0.32, 0.82, 0.47)) * 343
    field = (0.54 * np.sin(a + 0.7 * np.sin(b)) + 0.46 * np.sin(b + 1.25))[:, None]
    wisps = rng.random((n, 1)) < 0.12
    cut = np.clip(
        trim + spread * (field + rng.normal(0.0, 0.65, (n, 1))) - 0.12 * wisps,
        -0.123,
        0.38,
    )
    # Compress only the free ends. Keep velocity positive on every interval.
    v = s - cut * (np.maximum(s - 0.24, 0.0) / 0.76) ** 1.7
    idx = np.arange(n)[:, None]
    low = np.zeros_like(v, dtype=int)
    high = np.full_like(low, k - 1)
    for _ in range((k - 1).bit_length()):
        mid = (low + high) // 2
        before = s[idx, mid] <= v
        low, high = np.where(before, mid, low), np.where(before, high, mid)
    i = np.minimum(low, k - 2)
    f = (v - s[idx, i]) / np.maximum(s[idx, i + 1] - s[idx, i], 1e-8)
    q = p[idx, i] + f[..., None] * (p[idx, i + 1] - p[idx, i])
    tangent = p[:, -1] - p[:, k // 2]
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    side = np.cross(tangent, np.eye(3)[np.argmin(np.abs(tangent), axis=1)])
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-8)
    other = np.cross(tangent, side)
    curl = rng.normal(0.0, 0.19, (n, 1)) * (1 + 2 * wisps)
    angle = np.sin(3.7 * s + field) + 0.85 * field + curl
    width = np.minimum(drift / unit, length * 0.085) * s**2.55
    q += width[..., None] * (
        side[:, None] * angle[..., None]
        + other[:, None] * (0.57 * curl + 0.38 * field)[..., None]
    )
    # Taper before the original cut line to let light through between tufts.
    width = (1 - 0.78 * s**2.55) * (1 - 0.45 * wisps) * (0.86 - 0.1 * field)
    return q.astype("f"), (r * width).astype("f")


def feather_group(objects, *, seed=1, **options):
    counts = []
    for j, obj in enumerate(objects):
        p, r = read_uniform(obj)
        unit = abs(obj.matrix_world.to_3x3().determinant()) ** (1 / 3)
        q, w = feather_tips(p, r, unit, seed=seed + j, **options)
        obj.data.attributes["position"].data.foreach_set("vector", q.ravel())
        obj.data.attributes["radius"].data.foreach_set("value", w.ravel())
        obj.data.update_tag()
        counts.append(len(q))
    return sum(counts)
