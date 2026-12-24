"""Extend a registered parted groom over a live shoulder or collar.

Paths are authored in scalp space (+Z up, -Y forward). Solve an envelope from
the dressed upper body, route locks around its two sides, then transfer only
the hanging section into the shoulder frame. Keep the original point counts
so the carrier, hair shader and subsequent inertial modifiers stay live.
"""

import numpy as np
from .strand_extension import continue_paths
from .animated_socket import ramp
from .wardrobe_balance import transform


def shoulder_profile(cloth, width):
    """Upper front and back of a neckline, in half-head-width units."""
    q = np.asarray(cloth, float)
    if (
        not np.isfinite(width)
        or width <= 0
        or q.ndim != 2
        or q.shape[1] != 3
        or not np.isfinite(q).all()
    ):
        raise ValueError("Invalid support")
    q = q / width
    q = q[(abs(q[:, 0]) < 1.42) & (abs(q[:, 0]) > 0.51)]
    if len(q) < 96:
        raise ValueError("Insufficient collar support")
    shoulder = np.quantile(q[:, 2], 0.997)
    level = np.linspace(shoulder - 2.65, shoulder, 69)
    q = q[q[:, 2] > level[0] - 0.08]
    bounds = []
    for z in level:
        v = q[abs(z - q[:, 2]) < 0.055, 1]
        if len(v) < 3:
            raise ValueError("Incomplete shoulder envelope")
        bounds.append(np.quantile(v, [0.012, 0.988]))

    def fair(y):
        return np.convolve(
            np.pad(y, 2, mode="edge"), [0.09, 0.24, 0.34, 0.24, 0.09], "valid"
        )

    front, back = map(fair, np.array(bounds).T)
    return level, front, back


def _uniform(p, count):
    delta = np.linalg.norm(np.diff(p, axis=1), axis=2)
    arc = np.cumsum(np.maximum(delta, 1.0e-8), axis=1)
    arc = np.column_stack([np.zeros(len(p)), arc / arc[:, [-1]]])
    line = np.linspace(0, 1, count)[None, :]
    offset = 2.0 * np.arange(len(p))[:, None]
    lower = (
        np.searchsorted((arc + offset).ravel(), (line + offset).ravel()).reshape(
            len(p), count
        )
        - 1
    )
    i = np.arange(len(p))[:, None]
    j = np.clip(lower - i * p.shape[1], 0, p.shape[1] - 2)
    u = (line - arc[i, j]) / (arc[i, j + 1] - arc[i, j])
    return p[i, j] + u[:, :, None] * (p[i, j + 1] - p[i, j])


def hang(paths, radii, matrix, profile, *, width, layer, fall=1.48, seed=1):
    """Drape an ordered sheet. Return paths, radii, shoulder targets, transfer weights."""
    if layer not in ("mantle", "outer", "temple") or width <= 0 or fall <= 0:
        raise ValueError("Check the layer and length")
    level, front, back = profile
    shoulder = level[-1]
    n, length = paths.shape[:2]
    if length < 16 or radii.shape != (n, length) or not np.isfinite(paths).all():
        raise ValueError("Expect uniform sampled fibers")
    rng = np.random.default_rng(seed)
    # Coherent wisps by scalp neighbourhood, with separate phases at the part.
    cut = round(length * (0.49 if layer != "temple" else 0.51))
    root = np.array(paths[:, :cut], float) / width
    side = np.where(root[:, -1, 0] > 0.0, 1.0, -1.0)
    rx, ry, rz = (0.45 * root[:, 0] + 0.55 * root[:, cut // 2]).T
    phase = rx * 14 + ry * 9 + rz * 5
    wave = np.sin(phase) * 0.64 + np.sin(phase * 2.34) * 0.36
    curl = np.sin(phase * 0.68 + 1.21 * side)
    spray = rng.normal(size=(6, n))
    fly = rng.random(n) < 0.029
    dx = np.clip(spray[0], -2, 2) * (0.016 + 0.046 * fly)
    # Ease down the inflated crown and bring the outer layer closer to the skull.
    t = ramp(np.linspace(0, 1, cut) / 0.73)
    root[:, :, 0] *= 1.0 - (0.045 if layer == "outer" else 0.02) * t
    root[:, :, 2] -= t * 0.049 * ramp((root[:, :, 2] - 0.12) / 0.81)
    root[:, :, 0] += t * dx[:, None] * 0.44
    x, y, z = root[:, -1].T
    mantle = layer == "mantle"
    if layer == "temple":
        leading = np.ones(n, bool)
    elif mantle:
        leading = np.zeros(n, bool)
    else:
        leading = (y < 0.35 + 0.045 * wave) & (abs(x) > 0.61)
    # Smooth loft from a retained tangent towards an irregular perimeter.
    start = transform(matrix, root.reshape(-1, 3) * width).reshape(root.shape) / width
    x0, y0, z0 = start[:, -1].T
    outer = layer == "outer"
    rim = np.clip(0.59 * abs(x) + 0.33 * abs(rx) + 0.16, 0, 1.06)
    depth = np.where(leading, 0.92 if outer else 1.08, 1.13 if mantle else 1.02)
    drop = depth * fall + 0.24 * wave + 0.15 * curl + 0.09 * side + 0.10 * spray[1]
    drop -= fly * np.maximum(0.0, 0.19 * spray[3])
    drop = np.clip(drop, 0.46, 2.44)
    finish = np.minimum(shoulder - drop, z0 - 0.7)
    target = side * (
        np.maximum(0.77, rim) + 0.10 + 0.11 * wave + 0.08 * curl + 0.06 * side
    )
    target += dx + side * np.where(outer, 0.11, 0.015)
    rear = 0.88 * x0 + 0.17 * x + 0.09 * wave + 0.10 * curl + dx
    rear += np.where(outer, 0.14, 0.055) * side
    lateral = np.where(leading, target, rear)
    centers = []
    for k, u in enumerate((0.19, 0.40, 0.61, 0.82, 1.0)):
        h = z0 + (finish - z0) * u
        contact = ramp((shoulder + 0.65 - h) / 0.66)
        a = ramp(u / 0.86)
        bounce = np.sin(6.7 * u + phase * 0.51 + side)
        neck = np.exp(-0.5 * ((h - shoulder - 0.18) / 0.48) ** 2)
        xc = (1.0 - a) * x0 + a * lateral
        xc += u * (bounce * 0.054 + curl * 0.042 + spray[2] * 0.011)
        guard = 0.825 + 0.068 * wave + outer * 0.062 + 0.028 * side
        xc = np.where(leading, side * np.maximum(side * xc, guard * neck), xc)
        away = (
            0.089
            + 0.062 * (wave + 0.9)
            + 0.036 * bounce
            + (0.064 if outer else 0.013)
            + dx
        )
        # The front follows the bib, the back is led around the nape. Do not
        # project all the locks onto the same plane at the contact.
        face = np.interp(h, level, front) - away
        rearwall = np.interp(h, level, back) + away + 0.105 * ramp(1.0 - abs(x0))
        yc = y0 + (np.where(leading, face, rearwall) - y0) * contact
        yc += 0.044 * u * np.sin(8.0 * u + phase * 0.38) + 0.019 * spray[4] * u
        centers.append(np.column_stack([xc, yc, h]))
    p = continue_paths(start, np.stack(centers, axis=1), steps=6, tangent_samples=5)
    p = _uniform(p, length)
    u = np.linspace(0.0, 1.0, length)[None, :]
    fine = rng.standard_normal((n, length, 2))
    free = ramp(u / 0.36) * ramp((u - 0.21) / 0.51)
    p[:, :, :2] += free[:, :, None] * 0.0047 * (fine + np.roll(fine, 1, axis=1))
    w = ramp((shoulder + 0.64 - p[:, :, 2]) / 0.96) * ramp((u - 0.23) / 0.32)
    # Preserve root radius while letting the ends break into fine individual tips.
    r = np.median(radii[:, : max(3, length // 6)], axis=1)[:, None]
    r = r * (1.0 - 0.27 * u) * (0.99 - 0.95 * ramp((u - 0.56) / 0.44))
    r *= np.clip(1.0 + 0.1 * spray[5], 0.70, 1.27)[:, None]
    r *= np.where(fly, 0.66, 1.0)[:, None]
    world = p * width
    q = transform(np.linalg.inv(matrix), world.reshape(-1, 3)).reshape(p.shape)
    q[:, 0] = paths[:, 0]
    return tuple(np.asarray(x, "f") for x in (q, r, world, w))


def _bind(obj, body, goal, w):
    import bpy

    for name, kind, field, value in [
        ("aw_shoulder", "FLOAT_VECTOR", "vector", goal),
        ("aw_drape", "FLOAT", "value", w),
    ]:
        a = obj.data.attributes.new(name, kind, "POINT")
        a.data.foreach_set(field, np.ascontiguousarray(value, "f").ravel())
    g = bpy.data.node_groups.new("Draped tips • " + obj.name, "GeometryNodeTree")
    for io in ("INPUT", "OUTPUT"):
        g.interface.new_socket(
            name="Geometry", in_out=io, socket_type="NodeSocketGeometry"
        )

    def node(kind, x, y):
        n = g.nodes.new(kind)
        n.location = x, y
        return n

    link = g.links.new
    objinfo = node("GeometryNodeObjectInfo", -725, 130)
    objinfo.transform_space = "RELATIVE"
    objinfo.inputs["Object"].default_value = body

    def attr(name, kind, pos):
        a = node("GeometryNodeInputNamedAttribute", -725, pos)
        a.data_type = kind
        a.inputs["Name"].default_value = name
        return a.outputs["Attribute"]

    transform_node = node("FunctionNodeTransformPoint", -396, 155)
    link(objinfo.outputs["Transform"], transform_node.inputs["Transform"])
    link(attr("aw_shoulder", "FLOAT_VECTOR", -172), transform_node.inputs[0])
    blend = node("ShaderNodeMix", 42, 122)
    blend.data_type = "VECTOR"
    link(attr("aw_drape", "FLOAT", -365), blend.inputs[0])
    link(node("GeometryNodeInputPosition", -300, -150).outputs[0], blend.inputs[4])
    link(transform_node.outputs[0], blend.inputs[5])
    put = node("GeometryNodeSetPosition", 310, 300)
    link(node("NodeGroupInput", 0, 388).outputs[0], put.inputs["Geometry"])
    link(blend.outputs[1], put.inputs["Position"])
    link(put.outputs[0], node("NodeGroupOutput", 550, 300).inputs[0])
    m = obj.modifiers.new("Collar frame", "NODES")
    m.node_group = g
    obj.modifiers.move(len(obj.modifiers) - 1, 0)


def dress(layers, collar, *, width, fall=1.48, seed=42):
    """Fit long layers to a Z-up moving collar. Both objects use common units."""
    import bpy
    from .groom_finish import read_uniform
    from .dressed_detail import array

    ev = collar.evaluated_get(bpy.context.evaluated_depsgraph_get())
    profile = shoulder_profile(array(ev.data.vertices, "co"), width)
    for j, (kind, obj) in enumerate(layers.items()):
        if "aw_shoulder" in obj.data.attributes:
            raise ValueError("Groom is already fitted")
        m = np.asarray(collar.matrix_world.inverted() @ obj.matrix_world)
        if not np.isclose(np.linalg.det(m[:3, :3]), 1.0, atol=0.015):
            raise ValueError("Drape needs uniform common units")
        p, r = read_uniform(obj)
        goal = np.empty_like(p)
        w = np.empty_like(r)
        for start in range(0, len(p), 3600):
            sl = slice(start, start + 3600)
            p[sl], r[sl], goal[sl], w[sl] = hang(
                p[sl],
                r[sl],
                m,
                profile,
                width=width,
                layer=kind,
                fall=fall,
                seed=seed + start + j * 1024,
            )
        obj.data.attributes["position"].data.foreach_set("vector", p.ravel())
        obj.data.attributes["radius"].data.foreach_set("value", r.ravel())
        # Replace vertical ray projection for the old cropped hairstyle.
        prior = obj.modifiers.get("Surface support")
        if prior:
            obj.modifiers.remove(prior)
        _bind(obj, collar, goal, w)
        obj.data.update_tag()
        print("Drape", kind, len(p), np.quantile(goal[:, -1, 2], [0.1, 0.5, 0.9]))


def cascade(paths, radii, profile, *, unit, width, tuck, wave=0.009, seed=19):
    """Split a drape into a tucked side, a free fall and a broken shoulder edge.

    Paths are in the support frame. Reuse the groom's transported ribbon field
    on both routes before binding so acceleration acts on the finished cut.
    """
    from .groom_sweep import rake_paths

    if tuck not in (-1, 1) or width <= 0 or unit <= 0 or wave < 0:
        raise ValueError("Specify the side to tuck and a positive length scale")
    t = np.linspace(0, 1, paths.shape[1])[None, :]
    q = np.array(paths, float) / width
    rng = np.random.default_rng(seed)
    level, front, back = profile
    n, k = q.shape[:2]
    side = np.where(q[:, -1, 0] < 0.0, -1.0, 1.0)
    x, y, z = q[:, k // 2].T
    phase = 0.71 * np.sin(9.0 * x + 6.0 * y + 2.3 * z) + 0.29 * np.cos(
        13.0 * x - 9.0 * z
    )
    # Tuck a contiguous section behind the ear, leaving thin stray locks visible.
    toward = q[:, -1, 1] < 0.5 * (front[-1] + back[-1])
    tuck_mask = toward & (side == tuck) & ((phase > -0.38) | (rng.random(n) < 0.46))
    if tuck_mask.any():
        prefix = q[tuck_mask, : max(6, round(k * 0.32))]
        start = prefix[:, -1]
        bend = phase[tuck_mask]
        d = level[-1] - (1.24 + 0.26 * bend + 0.10 * rng.normal(size=len(bend)))
        knots = []
        for amount in (0.16, 0.32, 0.5, 0.71, 0.86, 1.0):
            h = (1.0 - amount) * start[:, 2] + amount * d
            follow = ramp((level[-1] + 0.98 - h) / 1.10)
            # Keep bundles on the rear side of the moving collar.
            depth = np.interp(h, level, back) + 0.18 + bend * 0.105
            longitudinal = start[:, 1] + (depth - start[:, 1]) * follow
            lateral = start[:, 0] + (
                tuck * (1.03 + 0.13 * bend + 0.18 * amount) - start[:, 0]
            ) * ramp(amount / 0.26)
            knots.append(np.c_[lateral, longitudinal, h])
        q[tuck_mask] = _uniform(
            continue_paths(prefix, np.stack(knots, axis=1), steps=5), k
        )
    q, r = rake_paths(
        q * width, radii, unit, spacing=width * unit * 0.18, amplitude=wave, seed=seed
    )
    q = q / width
    front_group = (toward & ~tuck_mask)[:, None]
    u = ramp((t - 0.275) / 0.725)
    curl = np.sin(12.9 * t + phase[:, None] * 2.4 + side[:, None] * 0.78)
    loose = np.sin(8.9 * t + phase[:, None] * 0.69)
    flick = 0.12 * curl + 0.11 * loose
    dimple = np.sin(12.3 * abs(q[:, -1, 0]) + 4.0 * q[:, -1, 1])[:, None]
    # Alternate thick curls and fine, shorter outer locks, in scene units.
    pos = np.where(front_group, 0.18, 0.11) * phase[:, None] + 0.11 * dimple
    pulse = ramp((t - 0.41) / 0.52)
    fan = np.where(front_group, 0.156, 0.145)
    lift = np.where(front_group, 0.37, 0.125)
    cut = lift + 0.226 * phase[:, None] + 0.078 * rng.normal(size=(n, 1))
    q[:, :, 2] += cut * u**1.8
    q[:, :, 0] += side[:, None] * ((fan + pos) * pulse + u * flick)
    q[:, :, 1] += u * (0.069 * curl + 0.054 * loose)
    # Separate lock centres, feather the finer edges and keep the roots unchanged.
    lateral = q[:, :, 0]
    lateral -= 0.036 * u * np.sin(18.3 * lateral + 1.81 * curl)
    reach = ramp((level[-1] + 0.25 - q[:, :, 2]) / 0.29)
    margin = 0.068 + 0.025 * curl
    for mask, direction, limit in (
        (front_group, -1.0, front),
        (~front_group, 1.0, back),
    ):
        clearance = direction * (q[:, :, 1] - np.interp(q[:, :, 2], level, limit))
        q[:, :, 1] += direction * mask * reach * np.maximum(0.0, margin - clearance)
    taper = 0.64 + 0.29 * (phase[:, None] + 1.0) / 2.0
    r *= 1.0 - ramp((t - 0.36) / 0.49) * (1.0 - taper)
    # Redistribute long intervals from the ear tuck without moving the roots.
    q[:, 2:-1] = (q[:, 1:-2] + 4.0 * q[:, 2:-1] + q[:, 3:]) / 6.0
    q = _uniform(q, k) * width
    q[:, 0] = paths[:, 0]
    return q.astype("f"), r.astype("f")


def style(layers, collar, *, width, tuck=-1, wave=0.009, seed=31):
    """Finish hanging clumps before the inertial pass. Operate at bind time."""
    import bpy
    from .dressed_detail import array
    from .groom_finish import read_uniform

    mesh = collar.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    profile = shoulder_profile(array(mesh.vertices, "co"), width)
    unit = abs(collar.matrix_world.to_3x3().determinant()) ** (1.0 / 3.0)
    for j, obj in enumerate(layers):
        p, r = read_uniform(obj)
        storage = obj.data.attributes["aw_shoulder"]
        q = array(storage.data, "vector").reshape(p.shape)
        m = np.array(obj.matrix_world.inverted() @ collar.matrix_world)
        roots = p[:, 0].copy()
        for s in range(0, len(p), 3200):
            a = slice(s, s + 3200)
            q[a], r[a] = cascade(
                q[a],
                r[a],
                profile,
                unit=unit,
                width=width,
                wave=wave,
                tuck=tuck,
                seed=seed + s + j * 53,
            )
        p[:] = transform(m, q.reshape(-1, 3)).reshape(p.shape)
        p[:, 0] = roots
        w = ramp((profile[0][-1] + 0.64 - q[:, :, 2] / width) / 0.96)
        w *= ramp((np.linspace(0, 1, p.shape[1])[None, :] - 0.23) / 0.32)
        storage.data.foreach_set("vector", q.ravel())
        obj.data.attributes["aw_drape"].data.foreach_set(
            "value", np.ascontiguousarray(w, "f").ravel()
        )
        obj.data.attributes["position"].data.foreach_set("vector", p.ravel())
        obj.data.attributes["radius"].data.foreach_set("value", r.ravel())
        obj.data.update_tag()
