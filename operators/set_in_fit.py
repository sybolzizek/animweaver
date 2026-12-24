"""Fit an open, set-in jacket to its sewing form in metres, X lateral, -Y front.

Solve in the drafting environment with SciPy. The small displacement volume
can also be sampled from Blender with NumPy, preserving trim and shape keys.
"""

import numpy as np
from .surface_fields import field_range as ramp


def plane_loops(vertices, faces, height):
    """Separate torso and arm sections by edge connectivity, even near the axilla."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    p = np.asarray(vertices, float)
    tri = np.asarray(faces)
    z = p[:, 2] - np.nextafter(float(height), np.inf)
    h = z[tri] > 0
    tri = tri[h.any(axis=1) & ~h.all(axis=1)]
    edges = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges = edges[(z[edges[:, 0]] > 0) != (z[edges[:, 1]] > 0)]
    if not len(edges):
        return []
    e, ids = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
    i, j = e.T
    q = p[i] + (p[j] - p[i]) * (z[i] / (z[i] - z[j]))[:, None]
    pair = ids.reshape(-1, 2).T
    count, label = connected_components(
        coo_matrix((np.ones(pair.shape[1]), pair), shape=(len(e), len(e))),
        directed=False,
    )
    return sorted([q[label == k] for k in range(count)], key=lambda v: -np.ptp(v[:, 0]))


def body_block(vertices, faces, shoulder, elbow):
    """Locate the arm/torso junction and measure a cross section below it."""
    from .surface_edit.differential import section_rows
    from scipy.spatial import ConvexHull

    p = np.asarray(vertices, float)
    a, b = np.array(shoulder, float), np.array(elbow, float)
    if a[0] <= 0 or b[2] >= a[2]:
        raise ValueError("expected a positive-X arm hanging down")

    def rings(z):
        return [r for r in plane_loops(p, faces, z) if np.ptp(r[:, 0]) > 0.2 * a[0]]

    lo, hi = b[2], a[2]
    if len(rings(lo)) < 3 or len(rings(hi)) >= 3:
        raise ValueError("separate arms required on sewing form")
    for _ in range(12):
        mid = (lo + hi) * 0.5
        if len(rings(mid)) >= 3:
            lo = mid
        else:
            hi = mid
    z = lo - 0.10 * (a[2] - b[2])
    ring = rings(z)[0]
    e = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    centre = a * 0.52 + b * 0.48
    axis = (b - a) / np.linalg.norm(b - a)
    u = np.cross(axis, [0, 1, 0])
    u /= np.linalg.norm(u)
    uv = np.stack([u, np.cross(axis, u)], axis=1)
    section = (section_rows(p, e, centre, axis) @ p - centre) @ uv
    arm = section[np.linalg.norm(section, axis=1) < 0.46 * a[0]]
    girth = ConvexHull(arm).area
    # Shoulder landmark as in the Simon adapter. Sample the skin over the joint.
    tip = a[0] + girth / (4 * np.pi)
    near = (abs(p[:, 0] - tip) < 0.06 * tip) & (abs(p[:, 1] - a[1]) < tip * 0.25)
    if not near.any():
        raise ValueError("missing deltoid surface")
    return dict(
        axilla=lo,
        bust=z,
        body=ConvexHull(ring[:, :2]).area,
        width=np.ptp(ring[:, 0]),
        front=-ring[:, 1].min(),
        back=ring[:, 1].max(),
        shoulder=tip,
        top=p[near, 2].max(),
        biceps=girth,
    )


def _pair(front, back, sleeve):
    # Front and back are sewn from centre outward, bottom to neck.
    side = np.flatnonzero(np.isin(front[:, -1], sleeve[-1]))
    neck = np.flatnonzero(np.isin(front[-1], back[-1]))
    if len(side) < 4 or not len(neck) or front[-1, -1] != sleeve[-1, -1]:
        raise ValueError("expected a connected set-in sleeve chart")
    return int(side[0]), int(neck[0])


def measure(p, panels, block, yoke):
    from scipy.spatial import ConvexHull

    front, back, sleeve, _ = panels
    ax, neck = _pair(front, back, sleeve)
    q = p[front]
    z = block["bust"]
    samples = []
    for panel in (front, back):
        for col in p[panel].transpose(1, 0, 2):
            order = col[:, 2].argsort()
            samples.append([np.interp(z, col[order, 2], col[order, k]) for k in (0, 1)])
    v = np.array(samples)
    envelope = ConvexHull(np.vstack([v, v * [-1, 1]])).area
    arc = sum(
        np.linalg.norm(np.diff(row, axis=0), axis=1).sum()
        for row in (v[: front.shape[1]], v[front.shape[1] :])
    )
    return dict(
        shoulder_span=2 * q[-1, -1, 0],
        shoulder_height=q[-1, -1, 2],
        underarm_drop=block["axilla"] - q[ax, -1, 2],
        envelope=envelope,
        panel_arc=2 * arc,
        depth=np.ptp(v[:, 1]),
        opening=2 * v[0, 0],
        yoke_rise=np.ptp(q[yoke, :, 2]),
        ease_open=envelope - block["body"],
    )


def fit(
    points,
    panels,
    block,
    arm,
    *,
    yoke,
    drop=0.041,
    shell=0.014,
    arm_ease=0.054,
    opening=0.096,
    step=0.008,
):
    """Return a smooth symmetric warp fitted to sewn landmarks, not an overall scale.

    panels: positive-X body front/back and sleeve front/back vertex grids.
    arm: shoulder and elbow joints. yoke: index of the front horizontal seam.
    drop, shell and arm_ease specify axillary drop, shoulder lift and sleeve ease.
    """
    from scipy.interpolate import RBFInterpolator

    p = np.asarray(points, float)
    front, back, sleeve, reverse = panels
    a, b = np.asarray(arm, float)
    ax, nk = _pair(front, back, sleeve)
    if (
        not ax < yoke < len(front) - 1
        or not np.isfinite([drop, shell, arm_ease, opening, step]).all()
        or min(drop, shell, arm_ease, opening, step) <= 0
    ):
        raise ValueError("invalid set-in fit")
    shoulder = p[front[-1, -1]]
    under = p[front[ax, -1]]
    target = block["axilla"] - drop
    rise = target - under[2]
    height = shoulder[2] - under[2]
    if abs(rise) > 0.28 * height:
        raise ValueError("redraft the armhole for this size")
    sx = block["shoulder"] - shoulder[0]
    sz = block["top"] + shell - shoulder[2]
    # The opening is measured separately from the material across the back.
    chest = p[np.vstack([front[ax - 1 : ax + 1], back[ax - 1 : ax + 1]])]
    side = block["width"] * 0.5 + 1.42 * shell
    front_ease = block["front"] + 1.55 * shell
    back_ease = block["back"] + 2.45 * shell
    anchor = []
    offset = []

    def add(v, d):
        anchor.extend(v.reshape(-1, 3))
        offset.extend(d.reshape(-1, 3))

    for panel, fore in ((front, True), (back, False)):
        cloth = p[panel]
        depth = front_ease if fore else back_ease
        depth_scale = depth / np.max(abs(cloth[ax : yoke + 1, :, 1]))
        torso_width = side / np.max(chest[:, :, 0])
        grid = np.linspace(0, 1, cloth.shape[1])
        # Keep the waistband and neck roll fixed. Take up excess predominantly
        # at the back and move the opening inward along the front facing.
        for i in np.unique(
            np.r_[
                np.linspace(0, ax, 9, dtype=int),
                ax + 2,
                yoke,
                yoke + 3,
                len(cloth) - 4,
                len(cloth) - 1,
            ]
        ):
            row = cloth[i]
            shift = np.zeros_like(row)
            level = (row[:, 2] - under[2]) / height
            cover = ramp(level, -1.24, 0.03) * ramp(level, 0.88, 0.28)
            front_edge = (opening * 0.5 - cloth[yoke, 0, 0]) if fore else 0
            shift[:, 0] = cover * (
                row[:, 0] * (torso_width - 1) * ramp(grid, 0.0, 0.58)
                + front_edge * (1 - ramp(grid, 0, 0.55))
            )
            shift[:, 1] = cover * row[:, 1] * (depth_scale - 1)
            shift[:, 2] = (
                rise
                * ramp(grid, 0.46, 1)
                * ramp(level, -0.66, 0)
                * ramp(level, 0.48, 0)
            )
            if i == yoke and fore:
                # Remove the arch introduced by equally spaced chart rows on a convex chest.
                shift[:, 2] = row[0, 2] + 0.025 * height * grid - row[:, 2]
            if i == len(cloth) - 1:
                amount = ramp(grid, grid[nk], 1)
                shift[:, 0] = sx * amount
                shift[:, 1] = (a[1] - shoulder[1]) * 0.5 * amount
                shift[:, 2] = sz * amount
            add(row[::2], shift[::2])
    # Lift both sides of the armscye together. The bottom follows the torso
    # while the crown follows the corrected shoulder line.
    for panel in (front, back):
        edge = p[panel[ax:, -1]]
        u = np.linspace(0, 1, len(edge))
        shift = np.zeros_like(edge)
        shift[:, 0] = min(side - under[0], 0) * (1 - ramp(u, 0, 0.33)) + sx * ramp(
            u, 0.55, 1
        )
        shift[:, 1] = -0.11 * edge[:, 1] + (a[1] - shoulder[1]) * 0.5 * ramp(u, 0.5, 1)
        shift[:, 2] = rise * ramp(u, 0.51, 0) + sz * ramp(u, 0.43, 1)
        add(edge, shift)
    # Estimate radial ease in the plane orthogonal to the humerus. The seam
    # of the lower sleeve and the cuff must not slide when the cap is re-cut.
    axis = (b - a) / np.linalg.norm(b - a)
    length = np.linalg.norm(b - a)
    from .surface_edit.differential import section_rows
    from scipy.spatial import ConvexHull

    es = []
    for g in (sleeve, reverse):
        es.extend(
            [
                np.stack([g[:-1].ravel(), g[1:].ravel()], 1),
                np.stack([g[:, :-1].ravel(), g[:, 1:].ravel()], 1),
            ]
        )
    u = np.cross(axis, [0, 1, 0])
    u /= np.linalg.norm(u)
    plane = np.stack([u, np.cross(axis, u)], 1)
    arm_ring = (
        section_rows(p, np.vstack(es), a + 0.48 * (b - a), axis) @ p - a
    ) @ plane
    sleeve_scale = np.clip(
        (block["biceps"] + arm_ease) / ConvexHull(arm_ring).area, 0.8, 1.06
    )
    for panel in (sleeve, reverse):
        v = p[panel[:-1:4, ::3]].reshape(-1, 3)
        t = (v - a) @ axis / length
        radial = v - (a + t[:, None] * (b - a))
        w = ramp(t, -0.30, 0.14) * ramp(t, 1.23, 0.55)
        shift = radial * ((sleeve_scale - 1) * w)[:, None]
        # A recut gusset extends into the inside sleeve; avoid a step at the join.
        inner = ramp(v[:, 0], a[0] + 0.2 * length, under[0])
        shift[:, 2] += rise * inner * ramp(t, 0.99, 0.58) * ramp(t, 0.08, 0.55)
        shift[:, 2] += sz * ramp(t, 0.14, -0.27)
        add(v, shift)
    # Smooth in the common bind space so trims and the lining can sample the
    # identical result even when their topology and skinning differ.
    src = np.array(anchor)
    goal = np.array(offset)
    scale = height * 0.34
    field = RBFInterpolator(
        src, goal, kernel="gaussian", epsilon=1 / scale, smoothing=0.062
    )
    lo = p.min(0) - 2 * step
    lo[0] = 0
    hi = p.max(0) + 2 * step
    shape = np.ceil((hi - lo) / step).astype(int) + 1
    if np.prod(shape) > 1500000:
        raise ValueError("excessive fit grid")
    query = np.indices(shape).reshape(3, -1).T * step + lo
    delta = field(query)
    delta[:, 0] *= ramp(query[:, 0], 0.0, opening * 0.45)
    delta *= ramp(query[:, 2], under[2] - height * 1.1, under[2] - height * 0.63)[
        :, None
    ]
    return dict(grid=delta.reshape((*shape, 3)).astype("f"), origin=lo, step=step)


def apply(points, grid, origin, step):
    """Trilinear sampling in bind space. No dependency on the drafting runtime."""
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() or step <= 0:
        raise ValueError("invalid points or step")
    sign = np.ones_like(p)
    sign[:, 0] = np.sign(p[:, 0])
    uv = (p * sign - origin) / step
    i = np.floor(uv).astype(int)
    u = uv - i
    valid = np.all((i >= 0) & (i < np.array(grid.shape[:3]) - 1), axis=1)
    ix = i[valid]
    delta = np.zeros_like(p)
    for k in np.ndindex((2, 2, 2)):
        weight = np.where(k, u[valid], 1 - u[valid]).prod(1)
        delta[valid] += weight[:, None] * grid[tuple((ix + k).T)]
    return p + delta * sign


def widen_shoulders(field, points, panels, *, yoke, extra_width):
    """Add total shoulder ease in metres to a fitted set-in shell before binding.

    Sample the existing fit in pattern space. The neck end of the shoulder
    stays fixed and the sleeve head moves with the outer shoulder seam.
    Fade down to the yoke on the torso, and to the armhole on the outer arm.
    """
    front, back, sleeve, _ = panels
    ax, neck = _pair(front, back, sleeve)
    if not ax < yoke < len(front) - 1:
        raise ValueError("expected a yoke between armhole and shoulder")
    p = apply(np.asarray(points)[front.ravel()], **field).reshape(*front.shape, 3)
    tip, _, top = p[-1, -1]
    run = tip - p[-1, neck, 0]
    base = p[yoke, :, 2].max()
    bottom = p[ax, -1, 2]
    step = float(field["step"])
    if run <= 4 * step or not bottom < base < top - 2 * step:
        raise ValueError("shoulder landmarks are unresolved on this fit grid")
    if not np.isfinite(extra_width) or not 0 <= extra_width <= run:
        raise ValueError(
            "expected total widening between zero and one shoulder seam run"
        )

    grid = field["grid"].copy()
    origin = field["origin"]
    x = origin[0] + np.arange(len(grid))[:, None, None] * step + grid[..., 0]
    z = origin[2] + np.arange(grid.shape[2]) * step + grid[..., 2]
    # Work in fitted coordinates so ease is additive even after contact limiting.
    lateral = ramp(x, tip - run * (2 / 3), tip - 2 * step)
    start = base + (bottom - base) * ramp(x, tip, tip + run / 2)
    height = ramp(z, start, (base + top) / 2)
    grid[..., 0] += 0.5 * extra_width * lateral * height
    return dict(field, grid=grid)


def contact_limit(field, points, faces, form, form_faces, *, fade=0.062):
    """Back off the common displacement volume only near new form intersections.

    Blender pass on the rest form, not a collision solver for the moving actor.
    Use the outer faces of a thick mesh. The original shell must already fit.
    """
    from .surface_fields import surface_tree
    from mathutils.kdtree import KDTree

    f = np.asarray(faces)
    p = np.asarray(points, float)
    body = surface_tree(form, form_faces)

    def hits(v):
        contacts = surface_tree(v, f).overlap(body)
        return np.unique([i for i, j in contacts]).astype(int)

    original = hits(p)
    if len(original):
        raise ValueError("intersecting sewing form before fit")
    grid = np.array(field["grid"], copy=True)
    safe = dict(field, grid=grid)
    step = float(field["step"])
    origin = field["origin"]
    for count in range(9):
        indices = hits(apply(p, **safe))
        if not len(indices):
            return safe
        vx = np.unique(f[indices])
        zone = p[vx].copy()
        zone[:, 0] = abs(zone[:, 0])
        tree = KDTree(len(zone))
        for i, x in enumerate(zone):
            tree.insert(x, i)
        tree.balance()
        low = np.maximum(0, np.floor((zone.min(0) - fade - origin) / step).astype(int))
        high = np.minimum(
            grid.shape[:3],
            np.ceil((zone.max(0) + fade - origin) / step).astype(int) + 1,
        )
        idx = np.indices(high - low).reshape(3, -1).T + low
        d = np.array([tree.find(x)[2] for x in idx * step + origin])
        factor = 0.76 if count < 8 else 0.0
        grid[tuple(idx.T)] *= (factor + (1 - factor) * ramp(d, 2 * step, fade))[:, None]
    if len(hits(apply(p, **safe))):
        raise ValueError("could not clear the form")
    return safe


def bind_fit(garment, details, field, *, locked=()):
    """Edit a sewn mesh and all matching trims in garment space before skinning."""
    from .garment_rest import rest_change
    from .surface_relief import displace

    def warp(p):
        return apply(p, **field)

    def panel(p):
        garment.data.calc_loop_triangles()
        tri = np.empty((len(garment.data.loop_triangles), 3), "i")
        garment.data.loop_triangles.foreach_get("vertices", tri.ravel())
        d = warp(p) - p
        size = np.linalg.norm(d, axis=1)
        d[size == 0] = [0, 0, 1]
        return displace(p, tri, direction=d, gain=size, min_ratio=0.2)[0]

    shifts = {garment.name: rest_change(garment, garment, panel)}
    for ob in details:
        if ob in locked or ob.name in shifts:
            continue
        shifts[ob.name] = rest_change(ob, garment, warp)
    return shifts


def ease_lining(shell, lining, *, max_take_in=0.13, steps=13):
    """Select the least side take-in that clears the outer panel in the bind pose.

    Keep hem and centre front registered. For an open torso with a sleeveless
    knit lining, not protective plates. A failure leaves the lining intact.
    """
    from . import garment_grain as gg
    from .surface_fields import surface_tree
    from .garment_rest import rest_change, transform

    p = gg._rest(shell)
    f = gg._tri(shell.data)
    layer = surface_tree(p, f)
    v = transform(shell.matrix_world.inverted() @ lining.matrix_world, gg._rest(lining))
    tri = gg._tri(lining.data)
    width = np.max(np.abs(v[:, 0]))
    if not 0 < max_take_in < 1 or steps < 1 or width == 0:
        raise ValueError("invalid lining fit")
    pairs = layer.overlap(surface_tree(v, tri))
    if not pairs:
        return 0.0
    lowest = v[tri[np.array([j for _, j in pairs])], 2].min()

    def inset(x):
        weight = ramp(x[:, 2], lowest - width, lowest) * ramp(
            abs(x[:, 0]), 0, width * 0.29
        )
        return x - x * [amount, amount * 0.25, 0] * weight[:, None]

    for amount in np.linspace(0, max_take_in, steps + 1)[1:]:
        if not layer.overlap(surface_tree(inset(v), tri)):
            rest_change(lining, shell, inset)
            return float(amount)
    raise ValueError("no collision-free lateral fit for knit layer")


def stabilize_yoke(
    obj, panels, yoke, *, compression_keys, paired=False, retention=0.20
):
    """Interfacing attenuates stacked fold corrections on a reinforced chest panel.

    Use the original chart vertex IDs carried by the subdivision mesh. Extend
    constraints over inserted vertices by adjacency, not 3D sleeve proximity.
    """
    from .garment_grain import _read, _smooth, _rest

    me = obj.data
    p = _rest(obj)
    n = len(p) // 2 if paired else len(p)
    if not 0 <= retention <= 1 or (paired and len(p) % 2):
        raise ValueError("invalid lining or stiffness")
    edges = _read(me.edges, "vertices", 2, "i")
    edges = edges[(edges < n).all(1)]
    seed = np.zeros(n)
    constrained = np.zeros(n)
    for indices in panels:
        if indices.min() < 0 or indices.max() >= n or not 0 < yoke < len(indices) - 1:
            raise ValueError("unregistered yoke")
        pts = p[indices]
        dist = np.linalg.norm(pts - pts[yoke : yoke + 1], axis=2)
        width = np.sum(np.linalg.norm(np.diff(pts[yoke], axis=0), axis=1))
        u = np.linspace(0, 1, indices.shape[1])
        seed[indices] = (
            ramp(dist, 0.76 * width, 0.26 * width) * ramp(u, 0, 0.18) * ramp(u, 1, 0.83)
        )
        constrained[indices] = 1
    weights = _smooth(seed, edges, 4) / np.maximum(0.06, _smooth(constrained, edges, 4))
    weights = _smooth(weights, edges, 4)
    if paired:
        weights = np.tile(weights, 2)
    ratio = 1 - (1 - retention) * weights[:, None]
    for key in compression_keys:
        if (
            key == me.shape_keys.reference_key
            or key.relative_key != me.shape_keys.reference_key
        ):
            raise ValueError("expected relative corrections on the original basis")
        coords = _read(key.data, "co")
        key.data.foreach_set(
            "co", np.ascontiguousarray(p + (coords - p) * ratio, "f").ravel()
        )
    me.update()
    return weights
