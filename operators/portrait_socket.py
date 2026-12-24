"""Mount a separately solved, live portrait on a finished, clothed Z-up FK actor.

A second armature carries expression, gaze and jaw. Only the socket is remeshed.
Use on a working copy, retaining the original bound actor as an immutable source.
"""

import numpy as np
from . import animated_socket as socket, body_bind, costume_bind
from .wardrobe_balance import bind_coordinates, rest_change, transform
from .dressed_detail import array


def _eyes(rig, names):
    v = np.array([rig.data.bones[n].head_local[:] for n in names])
    return v.mean(0), np.linalg.norm(v[1] - v[0])


def _position(o, rig, eval_mesh=False):
    import bpy

    if eval_mesh:
        ev = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
        p = array(ev.data.vertices, "co")
    else:
        p = bind_coordinates(o.data)
    return transform(rig.matrix_world.inverted() @ o.matrix_world, p)


def _ring(o, rig, z, *, lower):
    import bmesh

    m = rig.matrix_world.inverted() @ o.matrix_world
    if abs(m[2][0]) + abs(m[2][1]) > 1.0e-6 or m[2][2] <= 0:
        raise ValueError("Non-upright rest pose")
    plane = (z - m[2][3]) / m[2][2]
    mesh = o.data
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bmesh.ops.bisect_plane(
            bm,
            geom=[*bm.verts, *bm.edges, *bm.faces],
            plane_co=(0, 0, plane),
            plane_no=(0, 0, 1),
            clear_inner=not lower,
            clear_outer=lower,
            dist=1.0e-6,
        )
        bm.verts.index_update()
        edges = [
            tuple(v.index for v in e.verts)
            for e in bm.edges
            if e.is_boundary and all(abs(v.co.z - plane) < 2.0e-5 for v in e.verts)
        ]
        ring = socket.ordered_cycle(edges)
        bm.to_mesh(mesh)
        mesh.update()
    finally:
        bm.free()
    return ring


def _fit_cap(head, host, rig, center, unit):
    """Only the scalp inherits the original volume under the preserved groom."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    mesh = host.data
    co = _position(host, rig, True)
    tree = BVHTree.FromPolygons(co.tolist(), [p.vertices[:] for p in mesh.polygons])
    origin = center + np.array([0, 1.14, 0.31]) * unit

    def warp(p):
        q = (p - center) / unit
        w = socket.ramp((q[:, 2] - 0.34) / 0.6) * socket.ramp(
            (q[:, 1] + 0.56) / 0.49 + q[:, 2] - 0.81
        )
        w = np.maximum(
            w,
            socket.ramp((q[:, 1] - 1.48) / 0.66) * socket.ramp((q[:, 2] + 1.32) / 1.05),
        )
        out = p.copy()
        for i in np.flatnonzero(w > 0):
            hit = tree.ray_cast(Vector(origin), Vector(p[i] - origin).normalized())[0]
            if hit is not None:
                out[i] += w[i] * (np.asarray(hit) - p[i])
        return out

    return float(rest_change(head, rig, warp))


def _match_rim(head, rig, high, hp, low, lp, unit):
    """Continue the host neck cross section along the donor's local rays."""
    a = lp[low]
    b = hp[high]

    def section(a):
        c = 0.5 * (a.max(0) + a.min(0))
        q = a[:, :2] - c[:2]
        az = np.arctan2(q[:, 1], q[:, 0])
        return c, az, np.linalg.norm(q, axis=1)

    ca, ta, ra = section(a)
    cb, tb, rb = section(b)

    def warp(p):
        x = p[:, :2] - cb[:2]
        t = np.arctan2(x[:, 1], x[:, 0])
        r0 = np.interp(t, tb, rb, period=2 * np.pi)
        r1 = np.interp(t, ta, ra, period=2 * np.pi)
        h = (p[:, 2] - cb[2]) / unit
        # Do not remap the underside of the mandible.
        guard = socket.ramp((1.27 - np.linalg.norm(x, axis=1) / r0) / 0.26)
        w = socket.ramp(1 - h / 0.97) * np.maximum(guard, socket.ramp(1 - h / 0.16))
        v = p.copy()
        v[:, :2] += w[:, None] * ((ca - cb)[:2] + x * (r1 / r0 - 1)[:, None])
        return v

    return float(rest_change(head, rig, warp))


def _fade(mat, swatch, attr):
    tree = mat.node_tree
    bsdf = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    base = bsdf.inputs["Base Color"]
    mask = tree.nodes.new("ShaderNodeAttribute")
    mask.attribute_name = attr
    mix = tree.nodes.new("ShaderNodeMixRGB")
    mix.label = "Socket pigmentation"
    mix.inputs[2].default_value = (*swatch, 1.0)
    if base.is_linked:
        tree.links.new(base.links[0].from_socket, mix.inputs[1])
    else:
        mix.inputs[1].default_value = base.default_value
    tree.links.new(mask.outputs["Fac"], mix.inputs[0])
    tree.links.new(mix.outputs[0], base)
    mask.location = (bsdf.location.x - 520, bsdf.location.y + 300)
    mix.location = (bsdf.location.x - 230, bsdf.location.y + 260)


def _uv(o):
    active = next((u.name for u in o.data.uv_layers if u.active_render), None)
    if not active:
        return
    for mat in set(o.data.materials):
        if not mat or not mat.node_tree:
            continue
        t = mat.node_tree
        for n in list(t.nodes):
            if n.type == "TEX_IMAGE" and not n.inputs["Vector"].is_linked:
                ref = t.nodes.new("ShaderNodeUVMap")
                ref.uv_map = active
                ref.location = (n.location.x - 210, n.location.y)
                t.links.new(ref.outputs["UV"], n.inputs["Vector"])


def _ear_contact(studs, hp, rig, eyes, unit):
    from mathutils import Vector

    for stud in studs:
        loc = rig.matrix_world.inverted() @ stud.matrix_world.translation
        side = np.sign(loc.x)
        q = (hp - eyes) / unit
        ids = np.flatnonzero(
            (side * q[:, 0] > 1.06)
            & (q[:, 1] > 0.52)
            & (q[:, 1] < 1.88)
            & (q[:, 2] > -1.0)
            & (q[:, 2] < 0.27)
        )
        if not len(ids):
            continue
        lobe = q[ids]
        pt = np.array(
            [
                0.89 * lobe[:, 0].max() + 0.11 * lobe[:, 0].min()
                if side > 0
                else 0.89 * lobe[:, 0].min() + 0.11 * lobe[:, 0].max(),
                np.quantile(lobe[:, 1], 0.15),
                np.quantile(lobe[:, 2], 0.12),
            ]
        )
        i = ids[np.argmin(np.linalg.norm(lobe - pt, axis=1))]
        dest = hp[i] + np.array([side, -1, 0]) * 0.017 * unit
        mat = stud.matrix_world.copy()
        mat.translation = rig.matrix_world @ Vector(dest)
        stud.matrix_world = mat


def _fair_socket(skin):
    """Fair the joined edges after both rigs have evaluated. Preserve the jaw."""
    t = skin.modifiers[0].node_group
    node = t.nodes.new
    pos = node("GeometryNodeInputPosition")
    blur = node("GeometryNodeBlurAttribute")
    blur.data_type = "FLOAT_VECTOR"
    blur.inputs["Iterations"].default_value = 5
    mask = node("GeometryNodeInputNamedAttribute")
    mask.data_type = "FLOAT"
    mask.inputs["Name"].default_value = "aw_socket_fair"
    mix = node("ShaderNodeVectorMath")
    mix.operation = "SUBTRACT"
    scale = node("ShaderNodeVectorMath")
    scale.operation = "SCALE"
    setpos = node("GeometryNodeSetPosition")
    out = next(n for n in t.nodes if n.type == "GROUP_OUTPUT")
    link = t.links.new
    link(out.inputs[0].links[0].from_socket, setpos.inputs["Geometry"])
    link(pos.outputs[0], blur.inputs["Value"])
    link(blur.outputs["Value"], mix.inputs[0])
    link(pos.outputs[0], mix.inputs[1])
    link(mix.outputs[0], scale.inputs[0])
    link(mask.outputs["Attribute"], scale.inputs["Scale"])
    link(scale.outputs[0], setpos.inputs["Offset"])
    link(setpos.outputs[0], out.inputs[0])
    for n, x, y in [
        (pos, 530, 30),
        (mask, 960, -350),
        (blur, 749, -160),
        (mix, 960, 20),
        (scale, 1190, 20),
        (setpos, 1410, 420),
        (out, 1640, 420),
    ]:
        n.location = (x, y)


def mount(
    path,
    body,
    rig,
    *,
    eyes=("eye.L", "eye.R"),
    bone="head",
    supersede=(),
    studs=(),
    keep_groom=True,
    swatch=None,
):
    import bpy
    from mathutils import Matrix, Vector, Color

    ctx = bpy.context
    update = ctx.view_layer.update
    parent = ctx.scene.collection
    mode = rig.data.pose_position
    rig.data.pose_position = "REST"
    update()
    donor = body_bind.append_portrait(path, parent)
    face = next(
        o
        for o in donor.children
        if o.type == "MESH"
        and o.data.shape_keys
        and "Blink_L" in o.data.shape_keys.key_blocks
    )
    for child in list(donor.children_recursive):
        if keep_groom and child.type == "CURVES":
            bpy.data.objects.remove(child, do_unlink=True)
    for ob in supersede:
        ob.hide_set(True)
        ob.hide_render = True
    c, unit = _eyes(rig, eyes)
    origin, span = _eyes(donor, ("Eye.L", "Eye.R"))
    reg = (
        Matrix.Translation(Vector(c))
        @ Matrix.Scale(unit / span, 4)
        @ Matrix.Translation(Vector(-origin))
    )
    donor.matrix_world = rig.matrix_world @ reg
    update()
    costume_bind.attach(donor, rig, bone)
    update()
    for o in (body, face):
        for mod in list(o.modifiers):
            if mod.type == "SUBSURF":
                o.modifiers.remove(mod)
        _uv(o)
    update()
    if len(_position(body, rig, True)) != len(body.data.vertices):
        raise ValueError("Topology-changing modifier precedes neck socket")
    host = _position(body, rig, True)
    graft = _position(face, rig)

    def chin(p):
        q = (p - c) / unit
        sel = (q[:, 1] < -0.03) & (abs(q[:, 0]) < 0.34) & (q[:, 2] > -2.32)
        return p[sel, 2].min()

    z = min(chin(host), chin(graft)) - 0.21 * unit
    cap = _fit_cap(face, body, rig, c, unit) if keep_groom else 0.0
    low = _ring(body, rig, z - unit * 0.048, lower=True)
    high = _ring(face, rig, z + unit * 0.048, lower=False)
    update()
    lp = _position(body, rig, True)
    hp = _position(face, rig)
    delta = _match_rim(face, rig, high, hp, low, lp, unit)
    update()
    hp = _position(face, rig, True)
    _ear_contact(studs, hp, rig, c, unit)
    if swatch is None:
        pig = next(
            n.image
            for n in face.data.materials[0].node_tree.nodes
            if n.type == "TEX_IMAGE"
        )
        a = np.empty(pig.size[0] * pig.size[1] * 4, "f")
        pig.pixels.foreach_get(a)
        a = a.reshape(-1, 4)[::41, :3]
        swatch = np.median(a[(a[:, 0] > 0.045) & (a[:, 0] > a[:, 2] * 1.35)], axis=0)
        if not np.isfinite(swatch).all():
            raise ValueError("Specify a neck match swatch")
        if pig.is_float is False and pig.colorspace_settings.name == "sRGB":
            swatch = tuple(Color(swatch).from_srgb_to_scene_linear())
    field = "aw_socket_blend"
    for obj, p, rim, length in ((body, lp, low, 1.03), (face, hp, high, 0.43)):
        w = socket.ramp(1 - np.abs(p[:, 2] - p[rim, 2].mean()) / (length * unit))
        if obj == face:
            w *= socket.ramp((p[:, 1] - c[1]) / (unit * 0.29))
        w[rim] = 1
        socket._attr(obj, field, "FLOAT", w)
        guard = socket.ramp((p[:, 1] - c[1]) / (unit * 0.35))
        fair = guard * socket.ramp(1.0 - np.abs(p[:, 2] - z) / (0.57 * unit))
        socket._attr(obj, "aw_socket_fair", "FLOAT", fair)
        _fade(obj.data.materials[0], swatch, field)
    orders, faces = socket.zipper(lp[low], hp[high])
    out = socket._weld(
        body, face, low[orders[0]], high[orders[1]], faces, 0, unit * 3.0
    )
    socket._attr(out, field, "FLOAT", np.ones(len(out.data.vertices)))
    socket._attr(out, "aw_socket_fair", "FLOAT", np.ones(len(out.data.vertices)))
    _fair_socket(out)
    smooth = out.modifiers.new("Skin finish", "SUBSURF")
    smooth.levels = 1
    smooth.render_levels = 2
    rig.data.pose_position = mode
    donor.data.display_type = "STICK"
    donor.show_in_front = False
    update()
    return (
        out,
        face,
        donor,
        dict(
            ipd=float(unit),
            seam=float(z),
            rim=[len(low), len(high)],
            scalp=cap * float(unit / span),
            neck=delta * float(unit / span),
            color=list(map(float, swatch)),
        ),
    )
