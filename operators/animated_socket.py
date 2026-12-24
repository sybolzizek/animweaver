"""Continuous animated socket between a separately fitted head and skinned body.

The cut rims are in the rest frame of a Z-up rig. Keep the original deformation
stacks alive. A small zipper mesh samples both evaluated rims, then welds them.
"""

import numpy as np
from .dressed_detail import array
from .wardrobe_balance import rest_change, transform


def ramp(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def ordered_cycle(edges):
    adj = {}
    for i, j in edges:
        adj.setdefault(int(i), []).append(int(j))
        adj.setdefault(int(j), []).append(int(i))
    if len(adj) < 6 or any(len(a) != 2 for a in adj.values()):
        raise ValueError("Expected a single closed edge loop")
    ids = [min(adj)]
    seen = set(ids)
    for _ in range(1, len(adj)):
        other = [j for j in adj[ids[-1]] if j not in seen]
        if not other:
            raise ValueError("Disconnected rim")
        ids.append(other[0])
        seen.add(other[0])
    if ids[0] not in adj[ids[-1]]:
        raise ValueError("Open rim")
    return np.array(ids, dtype=int)


def zipper(bottom, top):
    """Triangle strip between two sampled loops. Return source permutations and faces."""
    orders = []
    params = []
    for ring in [bottom, top]:
        p = np.asarray(ring, dtype=float)
        center = (p.min(0) + p.max(0)) * 0.5
        xy = p[:, :2] - center[:2]
        if len(p) < 6 or not np.isfinite(p).all() or np.min(np.ptp(xy, axis=0)) < 1e-7:
            raise ValueError("Collapsed rim")
        ix = np.arange(len(p))
        if (
            np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - xy[:, 1] * np.roll(xy[:, 0], -1))
            < 0
        ):
            ix = ix[::-1]
        if orders:
            start = np.argmin(np.linalg.norm(p[ix] - bottom[orders[0][0]], axis=1))
            ix = np.roll(ix, -start)
        arc = np.r_[
            0, np.cumsum(np.linalg.norm(np.diff(p[np.r_[ix, ix[0]]], axis=0), axis=1))
        ]
        params.append(arc / arc[-1])
        orders.append(ix)
    n, m = map(len, orders)
    out = []
    i = j = 0
    while i < n or j < m:
        a, b = i % n, n + j % m
        if j == m or (i < n and params[0][i + 1] < params[1][j + 1]):
            out.append((a, (i + 1) % n, b))
            i += 1
        else:
            out.append((a, n + (j + 1) % m, b))
            j += 1
    return orders, out


def socket_weights(u):
    """Partition rotation over thorax, the two cervical links and the skull."""
    u = np.clip(np.asarray(u, float), 0.0, 1.0)
    head = ramp((u - 0.19) / 0.78)
    mid = 1.0 - head
    a = ramp(u / 0.55)
    b = 0.38 * ramp((u - 0.18) / 0.46)
    return np.stack([mid * (1 - a), mid * a * (1 - b), mid * a * b, head], axis=-1)


def _cut(obj, rig, slot, high):
    me = obj.data
    p = transform(
        rig.matrix_world.inverted() @ obj.matrix_world, array(me.vertices, "co")
    )
    me.calc_loop_triangles()
    tri = array(me.loop_triangles, "vertices", 3, "i")
    t = tri[array(me.loop_triangles, "material_index", 1, "i")[:, 0] == slot]
    idx = np.unique(t)
    end = p[idx, 2].max() if high else p[idx, 2].min()
    lim = np.ptp(p[idx, 2]) * 0.018
    band = t[(np.abs(p[t, 2] - end) < lim).any(1)]
    e, count = np.unique(
        np.sort(np.concatenate([band[:, [0, 1]], band[:, [1, 2]], band[:, [2, 0]]]), 1),
        axis=0,
        return_counts=True,
    )
    boundary = e[(count == 1) & (np.abs(p[e, 2] - end) < lim * 0.38).all(1)]
    return p, idx, ordered_cycle(boundary)


def _assign(obj, ids, names, values, amount):
    groups = obj.vertex_groups
    for name in names:
        if not groups.get(name):
            groups.new(name=name)
    slots = {g.index: g for g in groups if g.name.startswith("DEF-")}
    # Only replace deformation channels. Preserve face masks, hooks and fabric pins.
    for row, (i, w) in enumerate(zip(ids, amount)):
        i = int(i)
        origin = {
            g.group: g.weight for g in obj.data.vertices[i].groups if g.group in slots
        }
        dst = {k: v * (1 - w) for k, v in origin.items()}
        for name, t in zip(names, values[row]):
            k = groups[name].index
            dst[k] = dst.get(k, 0.0) + w * t
        for k, v in dst.items():
            if v > 1.0e-6:
                slots[k].add([i], float(v), "REPLACE")
            elif k in origin:
                slots[k].remove([i])


def _attr(obj, name, kind, v):
    a = obj.data.attributes.get(name) or obj.data.attributes.new(name, kind, "POINT")
    a.data.foreach_set(
        "value",
        np.ascontiguousarray(v, {"INT": "i", "BOOLEAN": "?", "FLOAT": "f"}[kind]),
    )


def _shader(face, lower, main, slot):
    # Match complete scattering and normal response at the seam, not just albedo.
    from .look_response import node

    m = face.data.materials[main].copy()
    face.data.materials[main] = m
    dst = lower.data.materials[slot]
    t = m.node_tree
    out = next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
    src = out.inputs["Surface"].links[0].from_socket
    other = next(n for n in dst.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    mirror = node(t, "BsdfPrincipled")
    for k in other.inputs:
        if k.is_linked:
            raise ValueError("Use a common body shader group for linked body materials")
        if hasattr(k, "default_value") and k.name in mirror.inputs:
            mirror.inputs[k.name].default_value = k.default_value
    field = node(t, "Attribute")
    field.attribute_name = "aw_socket_transition"
    mix = node(t, "MixShader")
    for val, sock in zip((field.outputs["Fac"], src, mirror.outputs[0]), mix.inputs):
        t.links.new(val, sock)
    t.links.new(mix.outputs[0], out.inputs["Surface"])


def _weld(lo, hi, lower, upper, faces, slot, span):
    import bpy

    mesh = bpy.data.meshes.new("Socket • adaptive zipper")
    objects = [lo, hi]
    rims = [lower, upper]
    co = np.vstack(
        [
            transform(o.matrix_world, array(o.data.vertices, "co")[ring])
            for o, ring in zip(objects, rims)
        ]
    )
    mesh.from_pydata(co.tolist(), [], faces)
    mesh.materials.append(lo.data.materials[slot])
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    mesh.update()
    out = bpy.data.objects.new("Skin • continuous shoulder girdle", mesh)
    bpy.context.scene.collection.objects.link(out)
    _attr(out, "aw_splice_id", "INT", np.r_[lower, upper])
    _attr(out, "aw_top", "BOOLEAN", np.arange(len(co)) >= len(lower))
    _attr(out, "aw_weld", "BOOLEAN", np.ones(len(co), bool))
    tree = bpy.data.node_groups.new("Animated socket", "GeometryNodeTree")
    out.modifiers.new("Continuous skin", "NODES").node_group = tree
    for io in ("INPUT", "OUTPUT"):
        tree.interface.new_socket(
            name="Geometry", in_out=io, socket_type="NodeSocketGeometry"
        )

    def node(k, x, y):
        n = tree.nodes.new(k)
        n.location = x, y
        return n

    def attr(name, dtype, y):
        a = node("GeometryNodeInputNamedAttribute", -910, y)
        a.data_type = dtype
        a.inputs["Name"].default_value = name
        return a.outputs["Attribute"]

    link = tree.links.new
    pos = node("GeometryNodeInputPosition", -910, -180)
    source = node("NodeGroupInput", -140, 540)
    put = node("GeometryNodeSetPosition", 100, 420)
    switch = node("GeometryNodeSwitch", -130, 170)
    switch.input_type = "VECTOR"
    index = attr("aw_splice_id", "INT", 20)
    link(attr("aw_top", "BOOLEAN", -290), switch.inputs["Switch"])
    join = node("GeometryNodeJoinGeometry", 365, 380)
    for j, (obj, rim) in enumerate(zip(objects, rims)):
        flag = np.zeros(len(obj.data.vertices), bool)
        flag[rim] = True
        _attr(obj, "aw_weld", "BOOLEAN", flag)
        info = node("GeometryNodeObjectInfo", -900, 760 - j * 345)
        info.transform_space = "RELATIVE"
        info.inputs["Object"].default_value = obj
        samp = node("GeometryNodeSampleIndex", -530, 490 - j * 365)
        samp.data_type = "FLOAT_VECTOR"
        samp.clamp = False
        link(info.outputs["Geometry"], samp.inputs["Geometry"])
        link(pos.outputs[0], samp.inputs["Value"])
        link(index, samp.inputs["Index"])
        link(samp.outputs["Value"], switch.inputs[1 + j])
        link(info.outputs["Geometry"], join.inputs["Geometry"])
        obj.hide_render = True
        obj.hide_set(True)
    link(source.outputs[0], put.inputs["Geometry"])
    link(switch.outputs[0], put.inputs["Position"])
    link(put.outputs[0], join.inputs["Geometry"])
    merge = node("GeometryNodeMergeByDistance", 610, 400)
    link(join.outputs[0], merge.inputs["Geometry"])
    link(attr("aw_weld", "BOOLEAN", -500), merge.inputs["Selection"])
    merge.inputs["Distance"].default_value = span * 0.00001
    link(merge.outputs[0], node("NodeGroupOutput", 850, 400).inputs[0])
    bpy.context.view_layer.update()
    ev = out.evaluated_get(bpy.context.evaluated_depsgraph_get())
    expected = sum(len(o.data.vertices) for o in objects)
    if len(ev.data.vertices) != expected:
        raise RuntimeError(
            ("Unmerged or coincident boundary", len(ev.data.vertices), expected)
        )
    return out


def join_animated(head, body, rig, bones, *, skin=(0, 0), match_shader=True):
    """Rig space Z up, face forward -Y. Skin slots in head/body order.

    Inputs must be separate single-user objects with stable vertex order.
    Body skin can be constant, or use match_shader=False for a shared shader.
    """
    if len(bones) != 4 or any(k not in rig.data.bones for k in bones):
        raise ValueError("Provide thorax, lower and upper cervical links and skull")
    if head.data.users > 1 or body.data.users > 1:
        raise ValueError("Copy shared mesh data before joining")
    a, ahi, high = _cut(head, rig, skin[0], False)
    b, blo, low = _cut(body, rig, skin[1], True)
    center = (
        np.percentile(a[high], [0, 100], axis=0).mean(0)
        + np.percentile(b[low], [0, 100], axis=0).mean(0)
    ) * 0.5
    scale = np.mean(np.ptp(a[high, :2], axis=0))
    if not 0 < scale or abs(a[high, 2].mean() - b[low, 2].mean()) > scale * 0.28:
        raise ValueError("Register the source necks in the same rest pose first")
    gap = scale * 0.046
    for upper, (obj, p, used, ring) in enumerate(
        ((body, b, blo, low), (head, a, ahi, high))
    ):
        side = 1 if upper else -1
        t = (p - center) / scale
        height = t[:, 2]
        dist = side * (p[:, 2] - np.mean(p[ring, 2])) / scale
        dx, dy = t[:, :2].T
        gate = ramp((0.88 - np.hypot(dx, dy)) / 0.22)
        fade = ramp((0.40 - dist) / 0.39) * gate
        q = p.copy()
        q[:, 2] += fade * (center[2] + side * gap * 0.5 - np.mean(p[ring, 2]))
        # Fair the lumpy, previously recessed cut onto a shared elliptical section.
        axis = (
            np.mean([np.ptp(a[high, :2], axis=0), np.ptp(b[low, :2], axis=0)], axis=0)
            * 0.46
        )
        radial = (p[:, :2] - center[:2]) / axis
        radial /= np.maximum(np.linalg.norm(radial, axis=1)[:, None], 0.01)
        flared = 1.0 + (0.09 * dist if upper else 0.70 * dist)
        q[:, :2] += fade[:, None] * (
            center[:2] + axis * radial * flared[:, None] - p[:, :2]
        )
        ids = used[(gate[used] > 0) & (dist[used] < 0.42)]
        clean = p.copy()
        clean[ids] = q[ids]
        rest_change(obj, rig, lambda _: clean)
        # Bring the underside of the moving jaw into the skull frame earlier.
        phase = (
            (clean[:, 2] - center[2]) / scale + 0.64 + ramp((-dy - 0.40) / 0.38) * 0.24
        ) / 1.24
        support = ramp((height + 0.68) / 0.43) * ramp((0.98 - np.hypot(dx, dy)) / 0.26)
        if upper:
            support = ramp((0.81 - height) / 0.20)
        ids = used[support[used] > 0.0001]
        _assign(obj, ids, bones, socket_weights(phase[ids]), support[ids])
        if upper:
            _attr(obj, "aw_socket_transition", "FLOAT", ramp((0.44 - height) / 0.33))
        else:
            for mod in obj.modifiers:
                if (
                    mod.type == "ARMATURE"
                    and not mod.use_deform_preserve_volume
                    and mod.vertex_group
                ):
                    g = obj.vertex_groups.get(mod.vertex_group)
                    if g:
                        g.remove([int(i) for i in ids[support[ids] > 0.97]])
    if match_shader:
        _shader(head, body, *skin)
    orders, faces = zipper(b[low], a[high])
    return _weld(body, head, low[orders[0]], high[orders[1]], faces, skin[1], scale)
