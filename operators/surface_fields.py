"""Geometry signals in world units. NumPy core with Blender adapters."""

import heapq
import math
import numpy as np


def field_range(x, start, end):
    """Smooth threshold, with optional inversion."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    if np.any(start == end):
        raise ValueError("empty range")
    u = np.clip((np.asarray(x) - start) / (end - start), 0, 1)
    return u * u * (3 - 2 * u)


def edge_distance(points, edges, sources):
    """Shortest distances along edges. Unreachable vertices have infinite distance."""
    graph = [[] for _ in points]
    d = np.full(len(graph), np.inf)
    queue = []
    for i, j in edges:
        length = float(np.linalg.norm(points[i] - points[j]))
        graph[i].append((j, length))
        graph[j].append((i, length))
    for i in sources:
        if i < 0 or i >= len(graph):
            raise IndexError(i)
        d[i] = 0
        heapq.heappush(queue, (0, int(i)))
    while queue:
        v, i = heapq.heappop(queue)
        if v > d[i]:
            continue
        for j, w in graph[i]:
            if v + w < d[j]:
                d[j] = v + w
                heapq.heappush(queue, (v + w, int(j)))
    return d


def measure(points, triangles, *, rest=None, feature_angle=None):
    """Area-weighted normal and signed dihedral curvature. Positive on outward ridges."""
    p = np.asarray(points, float)
    f = np.asarray(triangles)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not np.isfinite(p).all()
        or f.ndim != 2
        or f.shape[1] != 3
        or f.dtype.kind not in "iu"
        or not len(f)
        or f.min() < 0
        or f.max() >= len(p)
    ):
        raise ValueError("expected finite points and indexed triangles")
    a, b, c = p[f].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    area2 = np.linalg.norm(cross, axis=1)
    if np.any(area2 <= 1e-14):
        raise ValueError("degenerate triangle")
    fn = cross / area2[:, None]
    normals = np.zeros_like(p)
    np.add.at(normals, f.ravel(), np.repeat(cross, 3, axis=0))
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths < 1e-14):
        raise ValueError("isolated vertex or opposing normals")
    normals /= lengths[:, None]
    area = np.bincount(f.ravel(), np.repeat(area2 / 6, 3), minlength=len(p))
    src = f.ravel()
    dst = np.roll(f, -1, axis=1).ravel()
    keys = np.minimum(src, dst).astype(np.int64) * len(p) + np.maximum(src, dst)
    order = keys.argsort()
    _, first, count = np.unique(keys[order], return_index=True, return_counts=True)
    if np.any(count > 2):
        raise ValueError("non-manifold edge")
    head = order[first]
    edge = np.column_stack([src[head], dst[head]])
    shared = count == 2
    h = head[shared]
    other = order[first[shared] + 1]
    if np.any(src[h] != dst[other]):
        raise ValueError("inconsistent face winding")
    e = edge[shared]
    vec = p[e[:, 1]] - p[e[:, 0]]
    width = np.linalg.norm(vec, axis=1)
    n1, n2 = fn[h // 3], fn[other // 3]
    angle = np.arctan2((np.cross(n1, n2) * vec).sum(1) / width, (n1 * n2).sum(1))

    def accumulate(values):
        return np.bincount(
            e.ravel(), np.repeat(width * values, 2), minlength=len(p)
        ) / (4 * area)

    ridge = accumulate(np.maximum(angle, 0))
    valley = accumulate(np.maximum(-angle, 0))
    fields = dict(normal=normals, curvature=ridge - valley, ridge=ridge, valley=valley)
    if feature_angle is not None:
        seeds = np.unique(np.r_[edge[~shared], e[abs(angle) >= feature_angle]])
        fields["edge_distance"] = edge_distance(p, edge, seeds)
    if rest is not None:
        q = np.asarray(rest, float)
        if q.shape != p.shape or not np.isfinite(q).all():
            raise ValueError("invalid rest correspondence")
        i, j = edge.T
        base = np.linalg.norm(q[i] - q[j], axis=1)
        if np.any(base == 0):
            raise ValueError("collapsed rest edge")
        strain = np.linalg.norm(p[i] - p[j], axis=1) / base - 1
        fields["strain"] = np.bincount(
            edge.ravel(), np.repeat(strain, 2)
        ) / np.bincount(edge.ravel())
    return fields


def snapshot(obj):
    """Use a final mesh. Evaluate/apply topology changes before baking."""
    me = obj.data
    me.calc_loop_triangles()
    mat = np.array(obj.matrix_world)
    p = np.empty(3 * len(me.vertices), "f")
    f = np.empty(3 * len(me.loop_triangles), "i")
    me.vertices.foreach_get("co", p)
    me.loop_triangles.foreach_get("vertices", f)
    f = f.reshape(-1, 3)
    if np.linalg.det(mat[:3, :3]) < 0:
        f = f[:, ::-1]
    return p.reshape(-1, 3) @ mat[:3, :3].T + mat[:3, 3], f


def probes(
    points, normal, surface, *, others=None, radius=0.1, samples=8, epsilon=1e-5
):
    """Local normal-ray thickness, cosine-weighted occlusion, nearest other-object gap."""
    from mathutils import Vector

    if not 0 < epsilon < radius or samples < 1:
        raise ValueError("invalid probe settings")
    n = np.asarray(normal, float)
    if n.shape != np.shape(points) or not np.allclose(np.linalg.norm(n, axis=1), 1):
        raise ValueError("unit normals required")
    result = np.zeros((len(n), 4))
    for i, (point, axis) in enumerate(zip(points, n)):
        p, d = Vector(point), Vector(axis)
        hit = surface.ray_cast(p - epsilon * d, -d)
        if hit[0] is not None and hit[1].dot(d) < 0:
            result[i, 0:2] = hit[3] + epsilon, 1
        result[i, 3] = others.find_nearest(p)[3] if others is not None else np.inf
        u = d.orthogonal().normalized()
        v = d.cross(u)
        origin = p + epsilon * d
        for j in range(samples):
            phase = j * 2.3999632297
            r = ((j + 0.5) / samples) ** 0.5
            ray = (1 - r * r) ** 0.5 * d + r * (
                math.cos(phase) * u + math.sin(phase) * v
            )
            miss = radius
            for tree in (surface, others):
                if tree is not None:
                    distance = tree.ray_cast(origin, ray, radius)[3]
                    if distance is not None:
                        miss = min(miss, distance)
            result[i, 2] += (1 - miss / radius) / samples
    return dict(
        zip(("thickness", "thickness_valid", "occlusion", "contact_distance"), result.T)
    )


def publish(obj, fields, prefix="aw_"):
    """Write named Blender point attributes. Convert infinite distances to masks first."""
    me = obj.data
    if me.users > 1:
        raise ValueError("make shared mesh single-user before baking")
    for key, values in fields.items():
        a = np.asarray(values, "f")
        if (
            a.shape not in [(len(me.vertices),), (len(me.vertices), 3)]
            or not np.isfinite(a).all()
        ):
            raise ValueError(key)
        typ, prop = ("FLOAT", "value") if a.ndim == 1 else ("FLOAT_VECTOR", "vector")
        name = prefix + key
        attr = me.attributes.get(name) or me.attributes.new(name, typ, "POINT")
        if attr.domain != "POINT" or attr.data_type != typ:
            raise ValueError(name)
        attr.data.foreach_set(prop, a.ravel())
    me.update()


def layer(
    material,
    attribute,
    *,
    color=None,
    roughness=None,
    metallic=None,
    scale=None,
    shader=None,
):
    """Overlay selected Principled channels, optionally modulating mask with object noise."""
    tree = material.node_tree
    bs = shader or tree.nodes.get("Principled BSDF")
    if bs is None:
        raise ValueError("specify a Principled shader")
    link = tree.links.new

    def node(t, x, y):
        n = tree.nodes.new("ShaderNode" + t)
        n.location = (x, y)
        return n

    y = min(n.location.y for n in tree.nodes) - 550
    attr = node("Attribute", -1000, y)
    attr.attribute_name = attribute
    mask = attr.outputs["Fac"]
    if scale is not None:
        noise = node("TexNoise", -1200, y - 250)
        noise.inputs["Scale"].default_value = scale
        link(node("TexCoord", -1450, y - 250).outputs["Object"], noise.inputs["Vector"])
        remap = node("MapRange", -940, y - 250)
        for i, val in enumerate((0.28, 0.72, 0, 2), 1):
            remap.inputs[i].default_value = val
        link(noise.outputs["Fac"], remap.inputs[0])
        mul = node("Math", -720, y)
        mul.operation = "MULTIPLY"
        mul.use_clamp = True
        link(mask, mul.inputs[0])
        link(remap.outputs[0], mul.inputs[1])
        mask = mul.outputs[0]
    for i, (name, value) in enumerate(
        zip(("Base Color", "Roughness", "Metallic"), (color, roughness, metallic))
    ):
        if value is None:
            continue
        sock = bs.inputs[name]
        mix = node("MixRGB", -460, y - i * 215)
        mix.label = attribute + " / " + name
        link(mask, mix.inputs[0])
        if sock.is_linked:
            link(sock.links[0].from_socket, mix.inputs[1])
        else:
            mix.inputs[1].default_value = (
                tuple(sock.default_value) if not i else (sock.default_value,) * 3 + (1,)
            )
        mix.inputs[2].default_value = (*value, 1) if not i else (value,) * 3 + (1,)
        link(mix.outputs[0], sock)
    return material


def bake(
    obj,
    masks,
    *,
    neighbors=(),
    radius=0.1,
    samples=8,
    epsilon=1e-5,
    rest=None,
    feature_angle=None,
    prefix="aw_",
):
    """Bake caller-defined masks from a final mesh. Set samples=0 to skip spatial probes."""

    from .tailoring import collision_surface

    if obj.modifiers or obj.data.shape_keys:
        raise ValueError("bake on a resolved mesh copy")
    points, faces = snapshot(obj)
    signals = measure(points, faces, rest=rest, feature_angle=feature_angle)
    neighbors = list(neighbors)
    if obj in neighbors:
        raise ValueError("neighbors must exclude target")
    if samples:
        own = surface_tree(points, faces)
        signals.update(
            probes(
                points,
                signals["normal"],
                own,
                others=collision_surface(neighbors) if neighbors else None,
                radius=radius,
                samples=samples,
                epsilon=epsilon,
            )
        )
    publish(obj, masks(signals), prefix)
    return signals


def surface_tree(points, faces):
    """Build a probe target from snapshot(), retaining corrected winding under reflection."""
    from mathutils.bvhtree import BVHTree

    return BVHTree.FromPolygons(points.tolist(), faces.tolist(), all_triangles=True)
