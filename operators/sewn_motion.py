"""Animate pattern pins, evaluate Blender sewing springs, and weld the whole cache."""

import numpy as np


def weld_cache(pattern, frames, *, diagnostics=None):
    """Optionally report pre-weld separation and displacement in scene units."""
    a = np.asarray(frames)
    if a.ndim != 3 or a.shape[1:] != (pattern.count, 3) or not np.isfinite(a).all():
        raise ValueError("Invalid pattern cache")
    _, faces, index = pattern.join(a[0])
    out = np.zeros((len(a), index.max() + 1, 3), "f")
    for src, target in zip(a, out):
        np.add.at(target, index, src)
    out /= np.bincount(index)[None, :, None]
    if diagnostics is not None:
        pairs = np.asarray(sorted(pattern.stitches), dtype=int).reshape(-1, 2)
        diagnostics["pairs"] = pairs
        diagnostics["gap"] = np.linalg.norm(
            a[:, pairs[:, 0]] - a[:, pairs[:, 1]], axis=-1
        )
        diagnostics["shift"] = np.linalg.norm(out[:, index] - a, axis=-1)
    return out, faces, index


def vertex_mass_from_gsm(pattern, gsm):
    """Uniform Blender mass in kg for metric paper panels, before seam welding."""
    if not np.isfinite(gsm) or gsm <= 0 or not pattern.count:
        raise ValueError("Expected positive g/m² and a non-empty pattern")
    rest, _, faces, _, _ = pattern.arrays()
    a, b, c, d = rest[faces].transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(c - a, d - b), axis=-1) * 0.5
    if not len(areas) or not np.isfinite(areas).all() or np.any(areas <= 0):
        raise ValueError("Invalid rest area")
    return float(areas.sum(dtype=float) * gsm / (1000 * pattern.count))


def solve(
    pattern,
    guides,
    weights,
    colliders,
    *,
    quality=6,
    gap=0.003,
    force=2.0,
    bending=0.21,
    self_contact=False,
    exclude_stitches=False,
    metric_limit=None,
    flat_start=False,
    gravity=1.0,
    drag=3.0,
    mass=None,
    gsm=None,
    tension=38.0,
    compression=32.0,
    shear=22.0,
    diagnostics=None,
):
    import bpy
    from .blender_motion import _vertex_keys

    if gsm is not None:
        if mass is not None:
            raise ValueError("Choose gsm or explicit vertex mass")
        mass = vertex_mass_from_gsm(pattern, gsm)
    elif mass is None:
        mass = 0.175  # preserve existing shots
    if (
        not np.isfinite([mass, tension, compression, shear, bending, drag]).all()
        or mass <= 0
        or min(tension, compression, shear, bending, drag) < 0
    ):
        raise ValueError("Invalid fabric properties")
    g = np.asarray(guides, "f")
    w = np.asarray(weights, float)
    if (
        g.ndim != 3
        or g.shape[1:] != (pattern.count, 3)
        or len(g) < 2
        or not np.isfinite(g).all()
    ):
        raise ValueError("Invalid guides")
    if (
        w.shape != (pattern.count,)
        or not np.isfinite(w).all()
        or (w < 0).any()
        or (w > 1).any()
    ):
        raise ValueError("Invalid pin weights")
    s = bpy.context.scene
    start = s.frame_start
    end = start + len(g) - 1
    if end > s.frame_end:
        raise ValueError("Solver outside shot")
    before = s.frame_current
    s.frame_set(start)
    ob, mod = pattern.cloth(
        "Sewn motion",
        {i: v for i, v in enumerate(w) if v > 0},
        quality,
        gap,
        force,
        self_contact,
    )
    me = ob.data
    try:
        settings = mod.settings
        if metric_limit is not None:
            apply_metric_scale(ob, settings, pattern, metric_limit)
        settings.bending_stiffness = bending
        settings.air_damping = drag
        settings.mass = mass
        settings.tension_stiffness = tension
        settings.compression_stiffness = compression
        settings.shear_stiffness = shear
        settings.effector_weights.gravity = gravity
        if self_contact and exclude_stitches and pattern.stitches:
            group = ob.vertex_groups.new(name="Paired edges")
            group.add(np.unique(list(pattern.stitches)).tolist(), 1.0, "REPLACE")
            mod.collision_settings.vertex_group_self_collisions = group.name
        mod.collision_settings.collection = colliders
        mod.collision_settings.collision_quality = 3
        if flat_start:
            if metric_limit is not None:
                raise ValueError(
                    "Choose either flat initialization or metric compensation"
                )
            _mount_flat(ob, start)
        mod.point_cache.frame_start = start - (4 if flat_start else 0)
        mod.point_cache.frame_end = end
        if not np.allclose(g[0], pattern.arrays()[1], atol=1e-6):
            raise ValueError("Initial pose differs from pattern")
        if not np.allclose(g, g[0]):
            samples = np.ascontiguousarray(g).reshape(len(g), -1)
            _vertex_keys(
                ob, range(start, end + 1), samples, label="Guide", first_is_basis=True
            )
        if flat_start:
            for at in range(start - 4, start):
                s.frame_set(at)
                ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
        out = np.empty(g.shape, "f")
        for j in range(len(g)):
            s.frame_set(start + j)
            ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
            ev.data.vertices.foreach_get("co", out[j].ravel())
            if not np.isfinite(out[j]).all():
                raise ArithmeticError(f"invalid cloth frame {j + start}")
        return weld_cache(pattern, out, diagnostics=diagnostics)
    finally:
        bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.meshes.remove(me)
        s.frame_set(before)


def sample_grid(points, u, v, wrap=True):
    """Interpolate a T,U,V,3 cloth cache at multiple material coordinates."""
    a = np.asarray(points)
    if a.ndim != 4 or a.shape[-1] != 3 or min(a.shape[1:3]) < 2:
        raise ValueError("Expected frame by row by column by xyz")
    x, y = np.broadcast_arrays(np.asarray(u), np.asarray(v))
    n, m = a.shape[1:3]
    q = (x % 1) * n if wrap else np.clip(x, 0, 1) * (n - 1)
    t = np.clip(y, 0, 1) * (m - 1)
    i = q.astype(int)
    j = t.astype(int)
    h = (i + 1) % n if wrap else np.minimum(i + 1, n - 1)
    k = np.minimum(j + 1, m - 1)
    w = (q - i)[..., None]
    r = (t - j)[..., None]
    return (a[:, i, j] * (1 - w) + a[:, h, j] * w) * (1 - r) + (
        a[:, i, k] * (1 - w) + a[:, h, k] * w
    ) * r


def apply_metric_scale(ob, settings, pattern, limit):
    """Explicit isotropic fallback for hosts ignoring the rest key. Keep separate grain diagnostics."""
    if not 0 < limit < 1:
        raise ValueError("metric limit must lie in (0,1)")
    rest, p, f, _, _ = pattern.arrays()

    def area(q):
        a, b, c, d = q[f].transpose(1, 0, 2)
        return np.linalg.norm(np.cross(c - a, d - b), axis=-1) * 0.5

    def lump(q):
        return np.bincount(f.ravel(), np.repeat(area(q), 4), minlength=len(p))

    ratio = np.sqrt(lump(rest) / np.maximum(lump(p), 1e-12))
    shrink = np.clip(1 - ratio, -limit, limit)
    group = ob.vertex_groups.new(name="Local metric")
    lo = float(shrink.min())
    hi = float(shrink.max())
    settings.rest_shape_key = ob.data.shape_keys.key_blocks[0]
    settings.shrink_min = lo
    settings.shrink_max = hi
    if hi - lo > 1e-7:
        for i, w in enumerate((shrink - lo) / (hi - lo)):
            group.add([i], float(w), "REPLACE")
        settings.vertex_group_shrink = group.name
    return ratio


def _mount_flat(ob, start):
    """Initialize springs on the paper pattern, then hold the placed mesh until release."""
    flat = ob.data.shape_keys.key_blocks["Pattern"]
    flat.value = 1
    flat.keyframe_insert("value", frame=start - 4)
    flat.value = 0
    flat.keyframe_insert("value", frame=start - 3)
    fixture = ob.vertex_groups.new(name="Mount")
    fixture.add(list(range(len(ob.data.vertices))), 1.0, "REPLACE")
    mix = ob.modifiers.new("Release fixture", "VERTEX_WEIGHT_MIX")
    mix.vertex_group_a = "Pins"
    mix.vertex_group_b = fixture.name
    mix.mix_mode = "SET"
    mix.mix_set = "ALL"
    mix.mask_constant = 1
    mix.keyframe_insert("mask_constant", frame=start - 1)
    mix.mask_constant = 0
    mix.keyframe_insert("mask_constant", frame=start)
    ob.modifiers.move(len(ob.modifiers) - 1, 0)
