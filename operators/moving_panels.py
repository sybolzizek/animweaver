"""Pattern helpers for moving anatomical guides."""

import numpy as np


def joint_tube(points, transforms, stations, *, axis=(0, 0, 1), radius_scale=None):
    """Carry a ring grid across multiple joints without collapsing its cross sections.

    points: longitudinal rows x circumference x XYZ. transforms: frame x joint x 4 x 4.
    stations and optional radius_scale use the rest axial coordinate. End rings outside
    the first/last station are attached rigidly. No implicit choice of body proportions.
    """
    from .freeform import unit
    from .soft_motion import section_blend

    p, m, h = (np.asarray(v, float) for v in (points, transforms, stations))
    if (
        p.ndim != 3
        or p.shape[-1] != 3
        or len(p) < 2
        or p.shape[1] < 3
        or h.ndim != 1
        or len(h) < 2
        or m.ndim != 4
        or not len(m)
        or m.shape[1:] != (len(h), 4, 4)
        or np.shape(axis) != (3,)
        or not all(np.isfinite(v).all() for v in (p, m, h))
        or not np.allclose(m[:, :, 3, :], [0, 0, 0, 1])
    ):
        raise ValueError("Invalid tube, transforms or stations")
    c = p.mean(1)
    z = c @ unit(axis)
    if np.any(np.diff(z) <= 0):
        raise ValueError("Expected ascending longitudinal rows")
    ix, t = section_blend(z, h)
    scale = np.ones(len(h)) if radius_scale is None else np.asarray(radius_scale, float)
    if scale.shape != h.shape or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Invalid section scales")
    weights = ((1 - t) * scale[ix] + t * scale[ix + 1])[:, None, None]
    frames = []
    for pose in m:
        blend = pose[ix] + t[:, None, None] * (pose[ix + 1] - pose[ix])
        rot = blend[:, :3, :3]
        u, s, vt = np.linalg.svd(rot)
        if (s < 1e-6).any() or (np.linalg.det(rot) <= 0).any():
            raise ValueError("Folded or singular tube frame")
        centers = np.einsum("nij,nj->ni", rot, c) + blend[:, :3, 3]
        frames.append(
            centers[:, None, :]
            + np.einsum("nij,nkj->nki", u @ vt, (p - c[:, None, :]) * weights)
        )
    return np.stack(frames)


def check_anchors(cache, indices, targets, tolerance):
    """Track group centroids such as a cuff/boot or waistband/pelvis across frames."""
    p = np.asarray(cache, float)
    groups = [np.asarray(g) for g in indices]
    q = np.asarray(targets, float)
    if (
        p.ndim != 3
        or p.shape[-1] != 3
        or not len(p)
        or not groups
        or q.shape != (len(p), len(groups), 3)
        or not np.isfinite(p).all()
        or not np.isfinite(q).all()
        or not np.isfinite(tolerance)
        or tolerance < 0
        or any(
            v.ndim != 1
            or not len(v)
            or v.dtype.kind not in "iu"
            or v.min() < 0
            or v.max() >= p.shape[1]
            for v in groups
        )
    ):
        raise ValueError("Invalid attachments")
    dist = np.linalg.norm(
        np.stack([p[:, v].mean(1) for v in groups], axis=1) - q, axis=-1
    )
    return dict(
        peak=dist.max(axis=0).tolist(), failures=np.argwhere(dist > tolerance).tolist()
    )


def delayed_tips(obj, offsets, *, start=1, power=2.0):
    """Animate local-space tip displacement over native hair curves, holding roots."""
    import bpy

    v = np.asarray(offsets, float)
    if (
        obj.type != "CURVES"
        or v.ndim != 2
        or v.shape[1] != 3
        or not len(v)
        or not np.isfinite(v).all()
        or not np.isfinite(power)
        or power <= 0
    ):
        raise ValueError("Invalid curve or displacement")
    tree = bpy.data.node_groups.new("Distributed lag", "GeometryNodeTree")
    for side in ("INPUT", "OUTPUT"):
        tree.interface.new_socket(
            name="Geometry", in_out=side, socket_type="NodeSocketGeometry"
        )
    node = tree.nodes.new
    link = tree.links.new
    a = node("NodeGroupInput")
    out = node("NodeGroupOutput")
    setpos = node("GeometryNodeSetPosition")
    t = node("GeometryNodeSplineParameter")
    fade = node("ShaderNodeMath")
    fade.operation = "POWER"
    fade.inputs[1].default_value = power
    change = node("ShaderNodeVectorMath")
    change.operation = "SCALE"
    link(a.outputs[0], setpos.inputs["Geometry"])
    link(t.outputs["Factor"], fade.inputs[0])
    link(fade.outputs[0], change.inputs["Scale"])
    link(change.outputs[0], setpos.inputs["Offset"])
    link(setpos.outputs[0], out.inputs[0])
    for f, delta in enumerate(v, start):
        change.inputs[0].default_value = delta
        change.inputs[0].keyframe_insert(data_path="default_value", frame=f)
    obj.modifiers.new("Tip follow-through", "NODES").node_group = tree
    return tree


def floor_contact(cache, normal=(0, 0, 1), offset=0, blend=0.015):
    """One-sided smooth support for loose hems. Input points in world space."""
    p = np.asarray(cache, float)
    n = np.asarray(normal, float)
    if (
        p.shape[-1:] != (3,)
        or n.shape != (3,)
        or not np.isfinite(p).all()
        or not np.isfinite(n).all()
        or np.linalg.norm(n) < 1e-8
        or not np.isfinite([blend, offset]).all()
        or blend <= 0
    ):
        raise ValueError("Invalid plane or samples")
    n = n / np.linalg.norm(n)
    h = p @ n - offset
    correction = np.where(h < -blend, -h, np.maximum(0, blend - h) ** 2 / (4 * blend))
    return p + correction[..., None] * n


def ring_clearance(points, center, levels, minimum, *, gap, bandwidth, steps=4):
    """Required radius on a periodic ring at varying heights, along (sin,-cos).
    Use only the intended supporting skin in the ring's local frame.
    """
    p = np.asarray(points, float)
    h = np.asarray(levels, float)
    r = np.broadcast_to(np.asarray(minimum, float), h.shape).copy()
    c = np.asarray(center, float)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or c.shape != (2,)
        or h.ndim != 1
        or len(h) < 3
        or not all(np.isfinite(a).all() for a in (p, h, r, c, gap, bandwidth))
        or gap < 0
        or bandwidth <= 0
        or (r <= 0).any()
        or steps < 0
    ):
        raise ValueError("Invalid section")
    x, y = (p[:, :2] - c).T
    i = np.rint(np.arctan2(x, -y) * len(h) / (2 * np.pi)).astype(int) % len(h)
    within = np.abs(p[:, 2] - h[i]) < bandwidth
    np.maximum.at(r, i[within], np.hypot(x[within], y[within]) + gap)
    lower = r.copy()
    for _ in range(steps):
        r = np.maximum(lower, 0.5 * r + 0.25 * (np.roll(r, 1) + np.roll(r, -1)))
    return r


def sewn_tube(frames, widths, length, weights, count, collide, **kw):
    """Sew moving periodic grid panels. Input shape (frames, around, along, 3)."""
    from .tailoring import Pattern
    from .sewn_motion import solve

    g = np.asarray(frames, "f")
    if (
        g.ndim != 4
        or g.shape[-1] != 3
        or count < 2
        or g.shape[1] % count
        or g.shape[1] // count < 2
        or length <= 0
        or not np.isfinite(g).all()
    ):
        raise ValueError("Invalid panel grid or seam count")
    n, m = g.shape[1:3]
    k = n // count
    pat = Pattern()
    parts = []
    slices = []
    for j in range(count):
        ids = np.arange(j * k, (j + 1) * k + 1) % n
        patch = g[:, ids].copy()
        patch[:, 0] += 0.014 * (patch[:, 1] - patch[:, 0])
        patch[:, -1] += 0.014 * (patch[:, -2] - patch[:, -1])
        t = np.linspace(-0.5, 0.5, k + 1)[:, None]
        flat = np.stack(
            np.broadcast_arrays(
                j + np.array(widths)[None, :] * t / count,
                np.linspace(0, length, m)[None, :],
            ),
            axis=-1,
        )
        parts.append(pat.panel(str(j), flat, patch[0], flip=True))
        slices.append(patch.reshape(len(g), -1, 3))
    for j, part in enumerate(parts):
        pat.sew(part[-1], parts[(j + 1) % count][0])
    w = np.concatenate([np.broadcast_to(weights, (k + 1, m)).ravel() for _ in parts])
    samples, faces, remap = solve(pat, np.concatenate(slices, axis=1), w, collide, **kw)
    ids = remap[np.vstack([a[:-1] for a in parts])]
    p = samples[:, ids]

    return p


def correctives(obj, fields, start=1):
    """Key rest-space corrective modes before skinning. fields maps name to (displacement, samples)."""
    if not fields:
        return
    n = len(obj.data.vertices)
    for name, (delta, values) in fields.items():
        if (
            np.shape(delta) != (n, 3)
            or np.ndim(values) != 1
            or not len(values)
            or not np.isfinite(delta).all()
            or not np.isfinite(values).all()
            or np.max(np.abs(values)) > 10
        ):
            raise ValueError("Invalid corrective")
        if obj.data.shape_keys and name in obj.data.shape_keys.key_blocks:
            raise ValueError(name)
    if not obj.data.shape_keys:
        obj.shape_key_add(name="Basis")
    p = np.empty((n, 3), "f")
    obj.data.shape_keys.reference_key.data.foreach_get("co", p.ravel())
    for name, (delta, values) in fields.items():
        k = obj.shape_key_add(name=name, from_mix=False)
        k.data.foreach_set("co", np.ascontiguousarray(p + delta, "f").ravel())
        k.slider_min = min(0, float(min(values)))
        k.slider_max = max(1, float(max(values)))
        for i, a in enumerate(values, start):
            k.value = float(a)
            k.keyframe_insert(data_path="value", frame=i)

def inertial_offsets(
    track,
    *,
    fps=24,
    frequency=2.45,
    damping=0.66,
    inertia=0.26,
    drag=0.036,
    limit=0.065,
):
    """Drive displaced tips from the measured translation of their carrier.
    World-space displacement, free from camera panning; damped return after braking.
    Frequency in Hz and drag in seconds. The length limit uses input units.
    """
    p = np.asarray(track, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 3 or not np.isfinite(p).all():
        raise ValueError("Expected at least three finite positions")
    if min(frequency, fps, damping, limit) <= 0 or min(inertia, drag) < 0:
        raise ValueError("Invalid time or damping")
    v = np.gradient(p, axis=0) * fps
    a = np.gradient(v, axis=0) * fps
    omega = 2 * np.pi * frequency
    n = max(3, int(np.ceil(omega * (1 + damping) / (0.22 * fps))))
    dt = 1.0 / (fps * n)
    offset = np.zeros(3)
    speed = np.zeros(3)
    out = []
    for vel, accel in zip(v, a):
        g = -drag * vel - inertia * accel / omega**2
        for _ in range(n):
            speed += (omega**2 * (g - offset) - 2 * damping * omega * speed) * dt
            offset += speed * dt
        length = np.linalg.norm(offset)
        out.append(offset * (limit * np.tanh(length / limit) / max(length, 1e-12)))
    return np.array(out)
