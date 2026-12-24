"""Key sampled guide motion on hair curves using a small number of pose attributes."""

import numpy as np


def sampled_offsets(obj, frames, offsets):
    """Local displacements in point order. One delta field per time sample."""
    import bpy
    from .blender_motion import _linear

    samples = np.asarray(offsets, "f")
    if (
        obj.type != "CURVES"
        or len(frames) < 2
        or samples.shape != (len(frames), len(obj.data.points), 3)
        or not np.isfinite(samples).all()
        or not np.all(np.diff(frames) > 0)
    ):
        raise ValueError("Invalid curve samples")
    g = bpy.data.node_groups.new(obj.name + " follow", "GeometryNodeTree")
    g.interface.new_socket(
        name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"
    )
    g.interface.new_socket(
        name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"
    )

    def node(t, x, y):
        o = g.nodes.new(t)
        o.location = (x, y)
        return o

    link = g.links.new
    src = node("NodeGroupInput", 0, 0)
    geo = src.outputs[0]
    for i, frame in enumerate(frames):
        att = obj.data.attributes.new("Delta %d" % frame, "FLOAT_VECTOR", "POINT")
        att.data.foreach_set("vector", np.ascontiguousarray(samples[i]).ravel())
        x = (i + 1) * 225
        read = node("GeometryNodeInputNamedAttribute", x, -450)
        read.data_type = "FLOAT_VECTOR"
        read.inputs["Name"].default_value = att.name
        scale = node("ShaderNodeVectorMath", x, -235)
        scale.operation = "SCALE"
        link(read.outputs["Attribute"], scale.inputs[0])
        for j in range(max(0, i - 1), min(i + 2, len(frames))):
            v = scale.inputs["Scale"]
            v.default_value = float(i == j)
            v.keyframe_insert("default_value", frame=frames[j])
        move = node("GeometryNodeSetPosition", x, 0)
        link(scale.outputs[0], move.inputs["Offset"])
        link(geo, move.inputs[0])
        geo = move.outputs[0]
    link(geo, node("NodeGroupOutput", x + 225, 0).inputs[0])
    _linear(g.animation_data.action)
    mod = obj.modifiers.new("Guide motion", "NODES")
    mod.node_group = g
    return mod


def directional_clearance(points, tree, *, axis, outside, gap, reach):
    """Clamp guides against the first support hit along a view axis. Outside is a signed unit vector."""
    p = np.asarray(points, float).copy()
    if (
        p.shape[-1] != 3
        or not np.isfinite(p).all()
        or axis not in (0, 1, 2)
        or outside not in (-1, 1)
        or not 0 < gap < reach
    ):
        raise ValueError("Invalid guide projection")
    ray = np.eye(3)[axis] * outside
    for point in p.reshape(-1, 3):
        hit, _, _, dist = tree.ray_cast(point + reach * ray, -ray, reach + gap)
        if hit is not None:
            point[axis] += outside * max(0, reach - dist + gap)
    return p


def layered_follow(targets, release, softness, *, fps=24, tied=None):
    """Filter dense world-space guide goals. Release/softness/tied broadcast to (guides, points).

    Tied points share one centroid trajectory, retaining their own rest offsets.
    Project against evaluated supports after this step. This is a damped response,
    not an inextensible rod or a collision solver.
    """
    from .soft_motion import lag

    goals = np.asarray(targets, dtype=float)
    if goals.ndim != 4 or goals.shape[-1] != 3 or not goals.size:
        raise ValueError("Expected frame, guide, sample, xyz")
    def field(x):
        v = np.broadcast_to(np.asarray(x, float), goals.shape[1:3])
        if not np.isfinite(v).all() or v.min() < 0 or v.max() > 1:
            raise ValueError("Guide weights must be in [0,1]")
        return v[None, ..., None]

    w, k = field(release), field(softness)
    inner = lag(goals, fps=fps, frequency=4.8, damping=.82)
    outer = lag(goals, fps=fps, frequency=1.85, damping=.42)
    result = goals + w * ((inner - goals) + k * (outer - inner))
    if tied is not None:
        band = field(tied)
        mass = band.sum()
        if mass:
            center = (goals * band).sum(axis=(1, 2)) / mass
            travel = lag(center, fps=fps, frequency=2.55, damping=.62) - center[0]
            result += band * w * (goals[:1] + travel[:, None, None] - result)
    return result


def bundle_reserve(guides, strands, positions, *, axis, outside, quantile=.99):
    """Inward child spread per rail and knot, in common contact coordinates.

    positions are the normalized rail interpolation coordinates (one per strand).
    Apply as an extra outward margin before contact easing. Re-evaluate after
    rotation or styling. A quantile below one deliberately excludes outliers.
    """
    g = np.asarray(guides, float)
    q = np.asarray(strands, float)
    t = np.asarray(positions, float)
    if (g.ndim != 3 or g.shape[0] < 2 or g.shape[-1] != 3
            or q.ndim != 3 or q.shape[1:] != g.shape[1:] or t.shape != (len(q),)
            or axis not in (0, 1, 2) or outside not in (-1, 1)
            or not 0 < quantile <= 1 or not np.isfinite(g).all()
            or not np.isfinite(q).all() or not np.all((0 <= t) & (t <= 1))):
        raise ValueError("Invalid guide or strand correspondence")
    x = t * (len(g) - 1)
    index = np.minimum(x.astype(int), len(g) - 2)
    mix = (x - index)[:, None]
    base = g[index, :, axis] * (1 - mix) + g[index + 1, :, axis] * mix
    depth = np.maximum(0, outside * (base - q[:, :, axis]))
    reserve = np.zeros(g.shape[:2])
    for i in np.unique(index):
        height = np.quantile(depth[index == i], quantile, axis=0)
        reserve[i:i + 2] = np.maximum(reserve[i:i + 2], height)
    return reserve
