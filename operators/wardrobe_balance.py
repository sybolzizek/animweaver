"""Rest-space tailoring shared by skinned cloth, seams and their corrective shapes."""

from .dressed_detail import array
from .soft_motion import section_blend
from .garment_rest import bind_coordinates as bind_coordinates, rest_change, transform
import numpy as np


def taper(rig, *, chest=1.0, waist=1.0, shoulder=1.0, depth=1.0, hem=0.0):
    """A dimensionless fitted silhouette defined by the carrier's shoulder/hip heights."""
    b = rig.data.bones
    if "DEF-spine" in b:
        levels = (
            "DEF-spine",
            "DEF-spine.001",
            "DEF-spine.003",
            "DEF-spine.004",
            "DEF-spine.006",
        )
        stem = "upper_arm_fk"
    else:
        levels = ("spine05", "spine03", "spine01", "neck01", "head")
        stem = "upperarm01"
    left, right = (b[stem + side].head_local for side in (".L", ".R"))
    outer = abs(left.x - right.x) * 0.5
    stations = [b[name].head_local.z for name in levels]
    stations.insert(3, (left.z + right.z) * 0.5)
    if min(chest, waist, shoulder, depth) <= 0:
        raise ValueError("Invalid fit")

    def change(p):
        i, u = section_blend(p[:, 2], stations)

        def interp(values):
            v = np.asarray(values)
            return v[i] + (v[i + 1] - v[i]) * u

        x, y, z = p.T
        torso = 1 - np.clip((abs(x) - outer * 0.79) / (0.49 * outer), 0, 1)
        mix = torso * torso * (3 - 2 * torso)
        sx = interp([1, waist, chest, shoulder, 1.0, 1.0])
        sy = interp([1.0, 1.0, depth, depth, 0.998, 1.0])
        strength = mix + (1 - mix) * interp([0, 0, 0.26, 0.88, 0.12, 0])
        return np.stack(
            (
                x * (1 + (sx - 1) * strength),
                y * (1 + (sy - 1) * strength),
                z + mix * interp([hem, hem, 0.12 * hem, 0, 0, 0]),
            ),
            axis=1,
        )

    return change


def trouser_fit(obj, rig, *, seat=0.92, hem=1.04, folds=0.003, seed=3):
    """Fit leg sections, distribute slack in bands around the knee and boot.
    Use local section centres so the crease field works with rotated bind poses.
    """
    if min(seat, hem) <= 0 or folds < 0:
        raise ValueError("Invalid trouser proportions")

    def warp(p):
        x, y, z = p.T
        name = "L" if np.median(x) > 0 else "R"
        knee = rig.data.bones["shin_fk." + name].head_local.z
        hip = rig.data.bones["thigh_fk." + name].head_local.z
        height = hip - knee
        edges = np.linspace(z.min(), z.max(), 62)
        mid = (edges[:-1] + edges[1:]) * 0.5
        ix = np.clip(np.searchsorted(edges, z) - 1, 0, len(mid) - 1)
        q = np.stack(
            [
                np.median(p[ix == i, :2], axis=0) if np.any(ix == i) else [np.nan] * 2
                for i in range(len(mid))
            ]
        )

        def smooth(v):
            v = np.interp(mid, mid[np.isfinite(v)], v[np.isfinite(v)])
            return np.interp(
                z, mid, np.convolve(np.pad(v, 3, mode="edge"), np.ones(7) / 7, "valid")
            )

        x0, y0 = smooth(q[:, 0]), smooth(q[:, 1])
        a = np.arctan2(y - y0, x - x0)
        h = (z - knee) / height
        w = np.clip((h - 0.23) / 0.66, 0, 1)
        w = w * w * (3 - 2 * w)
        ankle = np.clip((z - z.min()) / (0.18 * height), 0, 1)
        flare = (hem - 1) * ankle * (1 - w)
        rng = np.random.default_rng(seed)
        lift = 0.0
        for root, spread, count in [(0, 0.18, 7), (-0.54, 0.11, 5), (0.57, 0.16, 6)]:
            for c in np.linspace(-1.0, 1.0, count):
                az = rng.uniform(-np.pi, np.pi)
                phase = (
                    h
                    - root
                    - c * spread
                    + rng.uniform(0.018, 0.105) * np.sin(a + az)
                    + 0.012 * np.sin(3 * a - az)
                )
                t = phase / rng.uniform(0.018, 0.045)
                lift = lift + np.exp(-t * t) * np.cos(t * 2.2) * (
                    0.56 + 0.44 * np.cos(az + a)
                ) * rng.uniform(0.46, 1.32)
        r = lift * folds * ankle
        xx = x + (x - x0) * (flare + (seat - 1) * w * 0.81) + (seat - 1) * x0 * w * 0.47
        yy = y + (y - y0) * (flare + (seat - 1) * w * (1.0 + 0.14 * np.sin(a)))
        return np.column_stack((xx + r * np.cos(a), yy + r * np.sin(a), z))

    return rest_change(obj, rig, warp)


def join_rings(top, lower, rig, *, inset=0.002):
    """Scarf a pair of overlapping neck tubes. Only the hidden cut boundaries recede."""

    def rest(o):
        return transform(
            rig.matrix_world.inverted() @ o.matrix_world, array(o.data.vertices, "co")
        )

    a, b = rest(top), rest(lower)
    z0 = a[:, 2].min()
    z1 = b[:, 2].max()
    if z1 <= z0 or z1 - z0 > 0.04:
        raise ValueError("Expected overlapping neck boundaries")
    band = a[a[:, 2] < z1]
    offset = (np.max(band[:, :2], 0) + np.min(band[:, :2], 0)) / 2

    def inset_ring(p, is_top):
        v = p[:, :2] - offset
        t = np.clip((p[:, 2] - z0) / (z1 - z0), 0, 1)
        w = 1.0 - t if is_top else t
        out = p.copy()
        out[:, :2] -= (
            v
            / np.maximum(0.001, np.linalg.norm(v, axis=1))[:, None]
            * (inset * w**2 * (3 - 2 * w))[:, None]
        )
        return out

    return [
        rest_change(o, rig, lambda p: inset_ring(p, o == top)) for o in (top, lower)
    ]


def lengthen_shell(
    vest,
    waist,
    *,
    coverage=0.53,
    ribcage=1.14,
    hem_width=1.20,
    fitted=False,
    neckline=0.0,
    ease=0.04,
):
    """Let an existing textured, UV-bearing top overlap a two-end skinned liner.
    Preserve neckline, sleeve opening and trims; damp strain over the abdomen.
    The lower panel takes the same animated hip contact as the liner.
    """
    import bpy
    from .render_layer_bind import field

    p = bind_coordinates(vest.data).astype(float)
    ring = transform(
        vest.matrix_world.inverted() @ waist.matrix_world,
        array(waist.data.vertices, "co"),
    )
    if not 0 < coverage < 1 or min(ribcage, hem_width) <= 0:
        raise ValueError("Invalid width/coverage")
    x, y, z = p.copy().T
    bottom, top = np.quantile(z, [0.006, 0.996])
    floor = np.quantile(ring[:, 2], 0.015)
    gap = bottom - floor
    if gap <= 0 or top <= bottom:
        raise ValueError("Invalid Z-up garment interface")

    def ramp(v):
        u = np.clip(v, 0, 1)
        return (3.0 - 2.0 * u) * u * u

    t = (top - z) / (top - bottom)
    cut = ramp((t - 0.12) / 0.43)
    belt = ramp((t - 0.47) / 0.53)
    offset = np.median(p[t > 0.82, 0])
    y0 = np.mean(np.quantile(p[t > 0.82, 1], [0.03, 0.97]))
    p[:, 0] = offset + (x - offset) * (
        1.0 + (ribcage - 1) * cut + (hem_width - ribcage) * belt
    )
    p[:, 1] = y0 + (y - y0) * (1.0 + 0.04 * cut + 0.15 * belt)
    weight = ramp((bottom - (z - gap * coverage * belt)) / gap)
    p[:, 2] -= gap * coverage * belt
    if fitted:
        if not -0.25 < neckline < 0.25 or not 0 <= ease < 0.35:
            raise ValueError("Invalid neck or belt ease")
        # The lower edge must follow the pelvis, even when thorax and belt
        # were registered at different angles. Match section centres and radii.
        waistline = ring[ring[:, 2] < np.quantile(ring[:, 2], 0.23)]
        lo, hi = np.quantile(waistline[:, :2], [0.01, 0.99], axis=0)
        hem = np.column_stack((x, y))[t > 0.88]
        left, right = np.quantile(hem, [0.01, 0.99], axis=0)
        if np.min(right - left) <= 0 or np.min(hi - lo) <= 0:
            raise ValueError("Degenerate garment section")
        uv = (np.column_stack((x, y)) - (left + right) * 0.5) / (right - left)
        target = (lo + hi) * 0.5 + uv * (hi - lo) * (1 + ease)
        blend = ramp((t - 0.44) / 0.53)
        chest = ramp((t + 0.05) / 0.39)
        p[:, 0] = offset + (x - offset) * (1 + (ribcage - 1) * (0.46 + 0.54 * chest))
        p[:, 1] = y0 + (y - y0) * (1 + 0.11 * chest)
        p[:, :2] += (target - p[:, :2]) * blend[:, None]
        # More even strain along the trunk; do not stretch the armholes.
        p[:, 2] = (
            z
            - gap * coverage * ramp((t - 0.27) / 0.76)
            - neckline * (top - bottom) * (1 - ramp(t / 0.74))
        )
        weight = ramp((t - 0.47) / 0.495)
    if waist.parent_type != "BONE":
        raise ValueError("Need a lower joint anchor")
    rest_change(vest, vest, lambda _: p)
    anchor = waist.parent
    m = vest.modifiers.get("Pelvic follow")
    group = vest.vertex_groups.get(m.vertex_group) if m else None
    if group:
        # Refit in place: don't stack two pelvis hooks or leave stale weights.
        group.remove(list(range(len(p))))
        steps = np.rint(weight * 128)
        for value in np.unique(steps):
            if value > 0:
                group.add(
                    np.flatnonzero(steps == value).tolist(),
                    float(value / 128),
                    "REPLACE",
                )
    else:
        group = field(vest, "Hem contact", weight)
    if m is None:
        m = vest.modifiers.new("Pelvic follow", "HOOK")
    m.object = anchor
    m.subtarget = waist.parent_bone
    m.falloff_type = "NONE"
    m.vertex_group = group.name
    m.matrix_inverse = (
        anchor.matrix_world @ anchor.pose.bones[m.subtarget].matrix
    ).inverted() @ vest.matrix_world
    bpy.context.view_layer.update()
    return float(gap * coverage)


def ribbed_liner(obj, *, rows=24, pressure=0.016, seed=82, inset=0.0):
    """Compress a sewn underlayer into the belt with nonuniform circumferential folds."""
    p = array(obj.data.vertices, "co").reshape(rows, -1, 3)
    a = np.linspace(0, 2 * np.pi, p.shape[1], endpoint=False)[None, :]
    t = np.linspace(0, 1, rows)[:, None]
    radial = p[:, :, :2] - p[:, :, :2].mean(axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    offset = 0
    for k in (2, 3, 5):
        offset = offset + np.sin(k * a + rng.uniform(0, 6.28)) / k
    f = np.sin(9 * np.pi * t + offset * 1.6) + 0.52 * np.sin(
        6 * np.pi * t - 0.89 * offset
    )
    p[:, :, :2] += (
        radial
        * (
            pressure * f * np.maximum(np.sin(np.pi * t), 0.0) ** 0.74
            - 0.026 * np.sin(np.pi * t) ** 2
            - inset
        )[:, :, None]
    )
    obj.data.vertices.foreach_set("co", p.astype("f").ravel())
    obj.data.update()
    m = obj.modifiers.get("Fold continuity") or obj.modifiers.new(
        "Fold continuity", "SUBSURF"
    )
    m.render_levels = 2
    m.levels = 1


def sleeve_volume(obj, armature, bones, *, gain=0.16):
    """Restore volume on the measured shaft of articulated upper/forearm segments.
    Uses actual skin weights. Leave hands, joints, attachments and face untouched.
    """
    if gain <= -1.0:
        raise ValueError("Invalid volume gain")
    lookup = {g.index: g.name for g in obj.vertex_groups if g.name in bones}
    if not lookup:
        return 0
    v = obj.data.vertices
    m = armature.matrix_world.inverted() @ obj.matrix_world
    p = transform(m, array(v, "co"))
    delta = np.zeros_like(p)
    groups = {i: [] for i in lookup}
    for pt in v:
        for g in pt.groups:
            if g.group in lookup:
                groups[g.group].append((pt.index, g.weight))
    for i, name in lookup.items():
        if not groups[i]:
            continue
        bone = armature.data.bones[name]
        a, b = np.array(bone.head_local), np.array(bone.tail_local)
        if np.linalg.norm(b - a) < 1.0e-5:
            continue
        ids, weights = np.asarray(groups[i]).T
        ids = ids.astype(int)
        t = np.clip((p[ids] - a) @ (b - a) / np.dot(b - a, b - a), 0.0, 1.0)
        radial = p[ids] - (a + t[:, None] * (b - a))
        fall = np.maximum(np.sin(np.pi * t), 0.0) ** 0.8 * np.minimum(
            1.0, weights * 1.35
        )
        delta[ids] += radial * (gain * fall)[:, None]
    if not np.isfinite(delta).all():
        raise ValueError("Non-finite sleeve fit")
    rest_change(obj, armature, lambda src: src + delta)
    return int((np.linalg.norm(delta, axis=1) > 1.0e-5).sum())
