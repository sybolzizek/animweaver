"""Rebuild the cervical transition of an animated_socket in bind space.

Fit an anatomical cross-section field between the two existing cuts. Interior
samples are independent of either triangulation. Exposed jaw and limb vertices
outside the transition keep their original weights and coordinates.
"""

import numpy as np
from .animated_socket import ramp, zipper, socket_weights


def _section(theta, h, aspect):
    # h is height from the join in units of the measured socket diameter.
    x, y = np.cos(theta), np.sin(theta)
    neck = ramp((h + 0.23) / 0.41)
    base = np.logaddexp(0.0, (-h + 0.035) / 0.074) * 0.074
    # Taper under the jaw, widening at the mastoid and towards the acromion.
    width = (0.416 + 0.65 * base + 0.037 * ramp((h - 0.32) / 0.43)) * aspect
    depth = 0.375 + 0.26 * base + 0.068 * ramp((h - 0.27) / 0.46)
    center = -0.025 - 0.104 * h + 0.084 * ramp((h - 0.47) / 0.48)
    # Two oblique sternocleidomastoid bands diverge towards the ears. Resolve
    # their height on the section itself so inserted rings share the profile.
    phi = np.arctan2(abs(x), -y)
    track = 0.66 + 1.03 * ramp((h + 0.33) / 1.03)
    band = np.exp(-0.5 * ((phi - track) / 0.205) ** 2)
    groove = np.exp(-0.5 * ((phi - track - 0.34) / 0.24) ** 2)
    peak = (0.026 * band - 0.010 * groove) * (0.6 + 0.4 * neck)
    peak += 0.010 * np.exp(-0.5 * (phi / 0.22) ** 2 - 0.5 * ((h - 0.17) / 0.16) ** 2)
    peak -= 0.012 * np.exp(-0.5 * (phi / 0.35) ** 2 - 0.5 * ((h + 0.05) / 0.19) ** 2)
    return np.column_stack(((width + peak) * x, center + (depth + peak) * y, h))


def _orientation(p):
    return np.arctan2(p[:, 1] / 0.426, p[:, 0] / 0.573)


def _drive(x):
    h = x[:, 2]
    front = ramp((-x[:, 1] - 0.30) / 0.43)
    return socket_weights((h + 0.39 + front * 0.21) / 1.19)


def _strip(low, high, idx0, idx1):
    orders, strip = zipper(low, high)
    index = np.r_[idx0[orders[0]], idx1[orders[1]]]
    return index[np.asarray(strip)]


def build(lower, upper, low, high, skin, *, aspect=1.0, rows=9, segments=144):
    """Return the two revised bind surfaces, masks and a welded bridge recipe.

    +Z up, -Y forward. low and high are ordered loops on separate objects.
    skin contains head skin indices only, excluding lash and eyeball surfaces.
    """
    if not 0.76 <= aspect <= 1.29 or rows < 3 or segments < 24:
        raise ValueError("Invalid socket proportions")
    low, high = np.asarray(low, int), np.asarray(high, int)
    limits = []
    for p, r in ((lower, low), (upper, high)):
        if (
            p.ndim != 2
            or p.shape[1] != 3
            or len(r) < 12
            or not np.isfinite(p).all()
            or len(np.unique(r)) != len(r)
        ):
            raise ValueError("Need clean ordered sockets")
        limits.append(np.percentile(p[r], [0, 100], axis=0))
    limits = np.array(limits)
    origin = limits.mean((0, 1))
    scale = np.ptp(limits, axis=1)[:, :2].mean()
    if scale < 1.0e-8 or abs(np.diff(limits.mean(1)[:, 2])[0]) > 0.33 * scale:
        raise ValueError("Register the neck cuts in a common bind space")
    a, b = [(np.asarray(p, float) - origin) / scale for p in (lower, upper)]
    start, end = -0.078, 0.182
    # The same continuous shoulder field also moves strap / fabric vertices
    # that share the support volume. Only skin vertices are reweighted later.
    x, y, h = a.T
    t = _orientation(a)
    dist = np.hypot(x / 0.573, y / 0.426)
    w = ramp((1.95 - dist) / 0.87) * ramp((h + 0.72) / 0.64)
    w[low] = 1.0
    floor = np.mean(h[low])
    ellipse = np.column_stack(
        (np.cos(t) * 0.573, np.sin(t) * 0.426, np.full(len(a), floor))
    )
    ref = _section(t, np.full(len(a), start), aspect)
    delta = ref - ellipse
    # Feather the neck base out over clavicles and the upper trapezius.
    arc = (
        ramp((abs(x) - 0.47) / 0.30)
        * ramp((1.62 - abs(x)) / 0.86)
        * ramp((h + 0.78) / 0.67)
    )
    clav = np.exp(-0.5 * ((h + 0.42 - 0.22 * abs(x)) / 0.062) ** 2) * ramp(
        (-y - 0.11) / 0.29
    )
    a1 = a + w[:, None] * delta
    a1[:, 2] -= 0.047 * arc
    a1[:, 1] -= 0.024 * clav * ramp(abs(x) / 0.27) * ramp((1.48 - abs(x)) / 0.43)
    a1[low] = ref[low]
    # Preserve the original underside of the jaw. The posterior surface has
    # to merge much higher, under the ear, than the anterior throat.
    x, y, h = b.T
    top = h[high].mean()
    z = h + (end - top) * ramp((0.549 - h) / (0.549 - top))

    chin = ramp((-y - 0.205) / 0.36)
    stop = 0.832 - 0.38 * chin
    f = ramp((stop - h) / (0.34 - 0.11 * chin)) * ramp((y + 0.798) / 0.239)
    f *= ramp((0.735 - abs(x)) / 0.14)
    mask = np.zeros(len(upper))
    mask[np.asarray(skin, int)] = 1
    f *= mask
    f[high] = 1.0
    center = b.copy()
    center[:, 1] += 0.124 * np.maximum(0, h - top)
    near = _section(_orientation(center), z, aspect)
    b1 = b + f[:, None] * (near - b)
    b1[high] = _section(_orientation(b[high]), z[high], aspect)
    # Keep the position monotonic on the anatomical rings at the two rims.
    heights = np.linspace(start, end, rows + 2)[1:-1]
    theta = np.linspace(0.0, 2 * np.pi, segments, endpoint=False)
    new = [_section(theta, np.full(segments, u), aspect) for u in heights]
    rings = [a1[low], *new, b1[high]]
    cuts = np.cumsum([0] + [len(m) for m in rings])
    order = [np.arange(i, j) for i, j in zip(cuts, cuts[1:])]
    tris = np.vstack(
        [
            _strip(rings[i], rings[i + 1], order[i], order[i + 1])
            for i in range(len(rings) - 1)
        ]
    )
    span = np.vstack(rings)
    lo_weight = ramp((1.39 - dist) / 0.38) * ramp((a[:, 2] + 0.44) / 0.34)
    lo_weight[low] = 1.0
    hi_weight = f.copy()

    def world(v):
        return (origin + scale * v).astype("f")

    return dict(
        lower=world(a1),
        upper=world(b1),
        points=world(span),
        tri=tris,
        bottom=order[0],
        top=order[-1],
        drive=_drive(span),
        unit=scale,
        low_w=lo_weight,
        high_w=hi_weight,
        low_drive=_drive(a1),
        high_drive=_drive(b1),
    )


def _soften(tree):
    link = tree.links.new
    put = next(n for n in tree.nodes if n.bl_idname == "GeometryNodeSetPosition")
    edge = next(
        n
        for n in tree.nodes
        if n.bl_idname == "GeometryNodeInputNamedAttribute"
        and n.inputs["Name"].default_value == "aw_weld"
    )
    link(edge.outputs["Attribute"], put.inputs["Selection"])
    # Average across the actual animated join, with zero displacement outside it.
    end = next(n for n in tree.nodes if n.bl_idname == "NodeGroupOutput")
    prev = end.inputs[0].links[0].from_socket
    end.location = (1700, 400)

    def new(kind, x, y):
        n = tree.nodes.new(kind)
        n.location = (x, y)
        return n

    mask = new("GeometryNodeInputNamedAttribute", 700, 40)
    mask.data_type = "FLOAT"
    mask.inputs["Name"].default_value = "aw_neck_ease"
    loc = new("GeometryNodeInputPosition", 625, -150)
    blur = new("GeometryNodeBlurAttribute", 846, -120)
    blur.data_type = "FLOAT_VECTOR"
    blur.inputs["Iterations"].default_value = 3
    link(loc.outputs[0], blur.inputs["Value"])
    mix = new("ShaderNodeMix", 1070, 35)
    mix.data_type = "VECTOR"
    link(mask.outputs["Attribute"], mix.inputs[0])
    link(loc.outputs[0], mix.inputs[4])
    link(blur.outputs["Value"], mix.inputs[5])
    setpos = new("GeometryNodeSetPosition", 1335, 400)
    link(prev, setpos.inputs["Geometry"])
    link(mix.outputs[1], setpos.inputs["Position"])
    link(setpos.outputs[0], end.inputs[0])


def install(out, body, head, rig, bones, *, body_slot=2, head_slot=0, **params):
    """Replace a two-rim animated_socket bridge with a separately skinned throat."""
    import bpy
    from .animated_socket import _attr, _assign
    from .wardrobe_balance import bind_coordinates, transform, rest_change
    from .dressed_detail import array

    skin = out.modifiers["Continuous skin"]
    old = out.data
    if len(bones) != 4 or any(n not in rig.data.bones for n in bones):
        raise ValueError("Supply the four ordered deform bones from chest to skull")
    rim = array(old.attributes["aw_splice_id"].data, "value", 1, "i").ravel()
    upper = np.zeros(len(rim), bool)
    old.attributes["aw_top"].data.foreach_get("value", upper)
    if "aw_neck_ease" in old.attributes:
        raise ValueError("Build once on a registered socket")
    low, high = rim[~upper], rim[upper]

    def region(obj, slot):
        me = obj.data
        me.calc_loop_triangles()
        faces = array(me.loop_triangles, "vertices", 3, "i")
        return np.unique(
            faces[array(me.loop_triangles, "material_index", 1, "i")[:, 0] == slot]
        )

    def rest(obj):
        return transform(
            rig.matrix_world.inverted() @ obj.matrix_world, bind_coordinates(obj.data)
        )

    lskin, hskin = region(body, body_slot), region(head, head_slot)
    r = build(rest(body), rest(head), low, high, hskin, **params)
    for obj, reg, key, side in [
        (body, lskin, "lower", "low"),
        (head, hskin, "upper", "high"),
    ]:
        rest_change(obj, rig, lambda p: r[key])
        a = r[side + "_w"]
        ids = reg[a[reg] > 1e-5]
        _assign(obj, ids, bones, r[side + "_drive"][ids], a[ids])
        mask = np.zeros(len(a))
        mask[ids] = 0.76 * a[ids]
        _attr(obj, "aw_neck_ease", "FLOAT", mask)
    me = bpy.data.meshes.new("Cervical • sectional loft")
    co = transform(out.matrix_world.inverted() @ rig.matrix_world, r["points"])
    me.from_pydata(co.tolist(), [], r["tri"].tolist())
    me.materials.append(body.data.materials[body_slot])
    me.polygons.foreach_set("use_smooth", np.ones(len(r["tri"]), bool))
    me.update()
    out.data = me
    ids = np.zeros(len(co), "i")
    ids[r["bottom"]], ids[r["top"]] = low, high
    flag = np.zeros(len(co), bool)
    flag[r["top"]] = True
    _attr(out, "aw_top", "BOOLEAN", flag)
    flag[r["bottom"]] = True
    _attr(out, "aw_weld", "BOOLEAN", flag)
    _attr(out, "aw_splice_id", "INT", ids)
    _attr(out, "aw_neck_ease", "FLOAT", np.full(len(ids), 0.76))
    _assign(out, np.arange(len(co)), bones, r["drive"], np.ones(len(co)))
    if skin.node_group.users > 1:
        skin.node_group = skin.node_group.copy()
    _soften(skin.node_group)
    deform = out.modifiers.new("Cervical chain", "ARMATURE")
    deform.object = rig
    deform.use_deform_preserve_volume = True
    out.modifiers.move(len(out.modifiers) - 1, 0)
    bpy.context.view_layer.update()
    return out
