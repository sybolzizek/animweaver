"""Keep a rigid finish on a shape-keyed animated support.

A fitted panel follows the armature first, its mid-surface is seated against
the actual posed wearer, then the original shell thickness and chamfer run.
"""

import numpy as np


def overlay(surface, parts, *, offset):
    """Add a one-sided live clearance pass. Offsets are in world metres."""
    if offset <= 0 or not np.isfinite(offset):
        raise ValueError("Invalid stand-off")
    count = 0
    for ob in parts:
        if surface == ob:
            raise ValueError("Invalid support")
        skin = next(m for m in ob.modifiers if m.type == "ARMATURE")
        if ob.modifiers.get("Layer clearance"):
            raise ValueError("Already seated")
        scale = abs(ob.matrix_world.to_3x3().determinant()) ** (1.0 / 3.0)
        if scale <= 1.0e-7:
            raise ValueError("Collapsed wearer transform")
        ob.modifiers.move(ob.modifiers.find(skin.name), 0)
        m = ob.modifiers.new("Layer clearance", "SHRINKWRAP")
        m.target = surface
        m.wrap_method = "NEAREST_SURFACEPOINT"
        m.wrap_mode = "OUTSIDE_SURFACE"
        m.offset = offset / scale
        ob.modifiers.move(len(ob.modifiers) - 1, 1)
        for m in ob.modifiers:
            if m.type == "SOLIDIFY":
                m.offset = 0
                m.thickness = min(abs(m.thickness), 1.24 * offset / scale)
        count += 1
    return count


def liner(surface, bones, mat, *, slot, threshold=0.125):
    """Fit an underlay on the continuous skinned region touched by a chain.

    Use a face assignment to keep the body's silhouette unchanged. Leave
    existing joints, exposed skin on other limbs and linked slots alone.
    """
    if not 0 < threshold <= 1:
        raise ValueError("Invalid weight threshold")
    idx = {surface.vertex_groups[k].index for k in bones}
    mesh = surface.data
    w = np.array(
        [sum(g.weight for g in v.groups if g.group in idx) for v in mesh.vertices]
    )
    ids = [
        p.index
        for p in mesh.polygons
        if p.material_index == slot and w[list(p.vertices)].mean() >= threshold
    ]
    if not ids:
        raise ValueError("Empty underlay")
    if mesh.users > 1:
        surface.data = mesh.copy()
        mesh = surface.data
    new = len(mesh.materials)
    mesh.materials.append(mat)
    for i in ids:
        mesh.polygons[i].material_index = new
    mesh.update()
    return len(ids)


def seat_yoke(vest, wearer, registered, *, ease=0.07, clearance=0.005):
    """Recover a registered shoulder fit on an extended, moving garment.

    Use the original chart at the shoulder line and the independently fitted
    hem below the rib cage. Only penetrations near the armholes are corrected
    after skinning. No shrinkwrap to arms at the abdomen or to fingers.
    """
    from .wardrobe_balance import bind_coordinates, rest_change
    from .render_layer_bind import field

    old = np.asarray(registered, float)
    p = bind_coordinates(vest.data).astype(float)
    if old.shape != p.shape or clearance <= 0 or ease < 0:
        raise ValueError("Requires registered pattern and positive clearance")
    z0, z1 = np.quantile(old[:, 2], [0.005, 0.995])
    if z1 <= z0:
        raise ValueError("No vertical extent")
    u = (z1 - old[:, 2]) / (z1 - z0)

    def blend(t):
        k = np.clip(t, 0.0, 1.0)
        return k * k * (3.0 - 2.0 * k)

    center = np.mean(np.quantile(old[:, :2], [0.015, 0.985], axis=0), axis=0)
    profile = old.copy()
    # Preserve the neck opening. Ease is distributed towards the side seam.
    profile[:, :2] += (old[:, :2] - center) * ease
    target = profile + (p - profile) * blend((u - 0.13) / 0.53)[:, None]
    target[:, 2] = profile[:, 2] + (p[:, 2] - profile[:, 2]) * blend((u - 0.23) / 0.38)
    rest_change(vest, vest, lambda _: target)
    scale = abs(vest.matrix_world.to_3x3().determinant()) ** (1.0 / 3.0)
    if scale < 1e-7:
        raise ValueError("Zero scale")
    group = field(vest, "Yoke support", 1 - blend((u - 0.25) / 0.27))
    m = vest.modifiers.new("Shoulder clearance", "SHRINKWRAP")
    m.target = wearer
    m.wrap_method = "NEAREST_SURFACEPOINT"
    m.wrap_mode = "OUTSIDE"
    m.offset = clearance / scale
    m.vertex_group = group.name
    # Relax locally, then let the existing detail and textile gauge finish it.
    k = vest.modifiers.new("Ease contact", "SMOOTH")
    k.vertex_group = group.name
    k.factor = 0.49
    k.iterations = 3
    before = next(
        (i for i, x in enumerate(vest.modifiers) if x.type in ("SUBSURF", "SOLIDIFY")),
        None,
    )
    if before is not None:
        vest.modifiers.move(vest.modifiers.find(m.name), before)
        vest.modifiers.move(vest.modifiers.find(k.name), before + 1)
    return float(np.max(np.linalg.norm(target - p, axis=1)) * scale)


def waist_contact(shell, wearer, slot):
    """Transfer an existing pelvis hook to the underlying sewn trunk region.

    Uses the outer chart's post-fit height-to-weight measurement. Permits
    different mesh densities, object origins and transforms. Arm skin is
    excluded even where the moving hand crosses the same height.
    """
    from .wardrobe_balance import bind_coordinates, transform
    from .render_layer_bind import field

    m = shell.modifiers["Pelvic follow"]
    n = shell.vertex_groups[m.vertex_group].index
    weights = np.array(
        [sum(g.weight for g in v.groups if g.group == n) for v in shell.data.vertices]
    )
    src = bind_coordinates(shell.data)
    mat = shell.matrix_world.inverted() @ wearer.matrix_world
    p = transform(mat, bind_coordinates(wearer.data))
    keep = np.zeros(len(p), bool)
    for f in wearer.data.polygons:
        if f.material_index == slot:
            keep[list(f.vertices)] = True
    if not np.any(keep):
        raise ValueError("Missing lower lining")
    bins = np.linspace(np.min(src[:, 2]), np.max(src[:, 2]), 47)
    ids = np.searchsorted(bins, src[:, 2], side="right")
    z = np.unique(ids)
    curve = np.array(
        [(np.mean(src[ids == i, 2]), np.median(weights[ids == i])) for i in z]
    )
    falloff = np.interp(p[:, 2], curve[:, 0], curve[:, 1])
    # Ease smoothly into the last section of the exposed trunk.
    high, low = p[keep, 2].max(), p[keep, 2].min()
    u = np.clip((high - p[:, 2]) / (0.23 * (high - low)), 0.0, 1.0)
    falloff *= keep * u * u * (3 - 2 * u)
    group = field(wearer, "Pelvic support", falloff)
    hook = wearer.modifiers.new("Inner belt contact", "HOOK")
    hook.object = m.object
    hook.subtarget = m.subtarget
    hook.falloff_type = "NONE"
    hook.matrix_inverse = m.matrix_inverse @ mat
    hook.vertex_group = group.name
    return float(falloff.max())
