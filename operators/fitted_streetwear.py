"""Contact-limited flared panels, body-following utility pockets and layered cloth.

All panel calculations are in the carrier rest frame. Contact comes from deformed
skin, so a motion change needs a rebake. Pose sampling never changes vertex ids.
"""

import numpy as np
from .wardrobe_balance import transform, bind_coordinates
from .dressed_detail import array
from . import look_response as lr


def unit(x):
    return x / np.maximum(1e-8, np.linalg.norm(x, axis=-1, keepdims=True))


def gate(x):
    q = np.clip(x, 0.0, 1.0)
    return q * q * (3.0 - 2.0 * q)


def circular(values, passes):
    for _ in range(passes):
        values = 0.5 * values + 0.25 * (
            np.roll(values, 1, -1) + np.roll(values, -1, -1)
        )
    return values


def phase(v, n):
    return np.arctan2(v[:, 1], v[:, 0]) * (n / (2 * np.pi)) % n


def ring(a, t):
    i = t.astype(int)
    return a[i % len(a)] * (1.0 - t + i) + a[(i + 1) % len(a)] * (t - i)


class Hem:
    """A belt-relative ruled shell over a measured angular envelope.

    The panel fibres rotate outward under contact instead of scaling to the
    radius of a lifted knee. Smoothing circulates pressure across adjacent
    pleats. The top seam stays at the rig's existing attachment.
    """

    def __init__(self, xyz, segments=64):
        p = np.array(xyz, float)
        if (
            p.ndim != 2
            or p.shape[1] != 3
            or len(p) < segments
            or not np.isfinite(p).all()
        ):
            raise ValueError("Need a measured hem in bind space")
        lo, hi = p[:, 2].min(), p[:, 2].max()
        if hi - lo < 1e-5 or segments < 12:
            raise ValueError("Invalid hem dimensions")
        self.n = segments
        self.top = hi - 0.20 * (hi - lo)
        self.length = self.top - lo
        self.center = 0.5 * (p[:, :2].max(0) + p[:, :2].min(0))
        d = p[:, :2] - self.center
        self.u = unit(d)
        self.t = phase(d, self.n)
        self.h = np.maximum(0, self.top - p[:, 2])
        radius = np.linalg.norm(d, axis=1)

        def sample(sub):
            k = np.rint(self.t[sub]).astype(int) % self.n
            count = np.bincount(k, minlength=self.n)
            r = np.bincount(k, weights=radius[sub], minlength=self.n) / np.maximum(
                1, count
            )
            if np.count_nonzero(count) < self.n // 4:
                raise ValueError("Open or incomplete hem")
            return circular(
                np.interp(
                    np.arange(self.n),
                    np.flatnonzero(count),
                    r[count > 0],
                    period=self.n,
                ),
                2,
            )

        self.belt = sample(np.abs(p[:, 2] - self.top) < self.length * 0.05)
        self.slope = np.arctan2(
            sample(self.h > 0.88 * self.length) - self.belt, self.length
        )
        self.original = p

    def fit(self, inside, clearance=0.012):
        q = np.asarray(inside)
        if q.ndim != 2 or q.shape[1] != 3 or not np.isfinite(q).all():
            raise ValueError("Invalid inner garment or skin")
        d = q[:, :2] - self.center
        t = phase(d, self.n)
        x = np.linalg.norm(d, axis=1) + clearance - ring(self.belt, t)
        y = self.top - q[:, 2]
        valid = (
            (y > 0.16 * self.length) & (x > 0) & (np.hypot(x, y) < 1.16 * self.length)
        )
        add = np.arctan2(x, y) - ring(self.slope, t)
        force = np.zeros(self.n)
        np.maximum.at(force, np.rint(t[valid]).astype(int) % self.n, add[valid])
        broad = circular(
            np.maximum.reduce([np.roll(force, j) for j in range(-3, 4)]), 7
        )
        return np.maximum(
            0, np.minimum(np.maximum(broad, force * 0.87), 1.03 - self.slope)
        )

    def pose(self, angles):
        # The waist stays stitched. A short bend radius replaces a hard hinge.
        turn = ring(angles, self.t) * gate(self.h / (0.32 * self.length))
        a = ring(self.slope, self.t)
        ds = self.h / np.maximum(0.5, np.cos(a))
        d = (np.sin(a + turn) - np.sin(a)) * ds
        dz = (np.cos(a) - np.cos(a + turn)) * ds
        return self.original + np.column_stack((d[:, None] * self.u, dz))


def slots(mesh):
    counts = array(mesh.polygons, "loop_total", 1, "i").ravel()
    mat = np.repeat(array(mesh.polygons, "material_index", 1, "i").ravel(), counts)
    vertices = array(mesh.loops, "vertex_index", 1, "i").ravel()
    return {int(k): np.unique(vertices[mat == k]) for k in np.unique(mat)}


def bake_hem(scene, body, rig, frames, inside, outer, bone):
    import bpy

    frames = tuple(frames)
    if not frames or any(a >= b for a, b in zip(frames, frames[1:])):
        raise ValueError("Ordered samples required")
    mesh = body.data
    basis = bind_coordinates(mesh)
    local = rig.matrix_world.inverted() @ body.matrix_world
    p = transform(local, basis)
    h = Hem(p[outer])
    # Restrict the contact domain in rest space. Exclude arms even when fists
    # pass close to the skirt, and keep both proximal and distal thigh samples.
    q = p[inside]
    height = h.length
    span = np.ptp(p[outer, :2], axis=0)
    use = (
        (q[:, 2] < h.top)
        & (q[:, 2] > h.top - 2.65 * height)
        & (np.abs(q[:, 0] - h.center[0]) < span[0] * 0.5)
    )
    use &= np.abs(q[:, 1] - h.center[1]) < span[1] * 0.53
    inside = inside[use]
    if len(inside) < 80:
        raise ValueError("No leg support")
    start = scene.frame_current, scene.frame_subframe, scene.camera
    poses = []
    try:
        for f in frames:
            scene.frame_set(f)
            obj = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
            coords = array(obj.data.vertices, "co")
            if len(coords) != len(p):
                raise ValueError("Requires a stable mesh")
            inv = (
                rig.data.bones[bone].matrix_local
                @ rig.pose.bones[bone].matrix.inverted()
            )
            q = transform(
                inv @ rig.matrix_world.inverted() @ obj.matrix_world, coords[inside]
            )
            poses.append(h.fit(q))
        # Isolate the skirt from the thigh. The new contact field already
        # includes its full motion, avoiding a second copy of the kick.
        ids = outer.tolist()
        for g in body.vertex_groups:
            if (
                g.name in rig.data.bones
                and g.name != bone
                and rig.data.bones[g.name].use_deform
            ):
                g.remove(ids)
        body.vertex_groups[bone].add(ids, 1.0, "REPLACE")
        if not mesh.shape_keys:
            body.shape_key_add(name="Basis")
        peaks = []
        for i, f in enumerate(frames):
            left = poses[max(0, i - 1)]
            right = poses[min(len(poses) - 1, i + 1)]
            value = 0.73 * poses[i] + 0.20 * left + 0.07 * right
            value = np.maximum(value, 0.91 * poses[i])
            out = basis.copy()
            out[outer] = transform(local.inverted(), h.pose(value))
            peaks.append(float(np.max(np.linalg.norm(out - basis, axis=1))))
            key = body.shape_key_add(name="Hem contact %03d" % f, from_mix=False)
            key.data.foreach_set("co", out.ravel())
            for j in range(max(0, i - 1), min(len(poses), i + 2)):
                key.value = float(j == i)
                key.keyframe_insert("value", frame=frames[j])
        return peaks
    finally:
        scene.frame_set(start[0], subframe=start[1])
        scene.camera = start[2]


def pocket_field(shell, block):
    """Infer the outside face of a cargo pocket from the leg chart.
    Preserve flap and strap spacing through a common normal displacement.
    """
    sign = np.sign(np.median(block[:, 0]))
    c = block.mean(0)
    span = np.ptp(block, axis=0)
    if not sign or np.min(span) < 1e-5:
        raise ValueError("Collapsed pocket")
    band = shell[np.abs(shell[:, 2] - c[2]) < 0.5 * span[2]]
    if len(band) < 24:
        raise ValueError("No support at pocket height")
    radius = np.maximum(np.ptp(band[:, :2], axis=0) * 0.5, 0.4 * span[1])
    mid = (
        np.percentile(band[:, :2], 97, axis=0) + np.percentile(band[:, :2], 3, axis=0)
    ) * 0.5

    def warp(v):
        q = v.copy()
        u = np.clip((q[:, 1] - mid[1]) / radius[1], -0.95, 0.95)
        bend = radius[0] * (np.sqrt(1 - u * u) - 1)
        t = (q[:, 2] - c[2]) / span[2]
        v = (q[:, 1] - c[1]) / span[1]
        billow = 0.12 * span[0] * np.cos(3.1 * t) * np.cos(3.1 * v)
        q[:, 0] += sign * (0.64 * bend + billow - 0.12 * span[0])
        q[:, 2] += span[2] * 0.09 * (0.5 * t - v * v)
        return q

    return warp


def rest_field(mesh, xyz, seam=None):
    name = "aw_garment_rest"
    a = mesh.attributes.get(name) or mesh.attributes.new(name, "FLOAT_VECTOR", "POINT")
    a.data.foreach_set("vector", np.ascontiguousarray(xyz, "f").ravel())
    if seam is not None:
        n = "aw_garment_seam"
        a = mesh.attributes.get(n) or mesh.attributes.new(n, "FLOAT", "POINT")
        a.data.foreach_set("value", np.ascontiguousarray(seam, "f").ravel())


def material(
    mat,
    *,
    color=None,
    tooth=1.0,
    sheen=0.14,
    rough=0.56,
    wear=0.19,
    skin=False,
    metal=False,
    seams=False,
    coat=0.0,
):
    """Break up specular lobes with nested, surface-locked yarn / grain.
    Optional metric field for stitching and pressure, shared across skinned parts.
    """
    if mat.get("aw_street"):
        return
    t = mat.node_tree
    p = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")

    def setv(socket, val):
        if hasattr(val, "is_output"):
            t.links.new(val, socket)
        else:
            for link in list(socket.links):
                t.links.remove(link)
            socket.default_value = val

    def mix(x, y, weight):
        a = lr.node(t, "MixRGB", Fac=weight, Color1=x, Color2=y)
        a.blend_type = "MULTIPLY"
        return a.outputs[0]

    def add(x, y):
        n = lr.node(t, "Math")
        n.operation = "ADD"
        setv(n.inputs[0], x)
        setv(n.inputs[1], y)
        return n.outputs[0]

    a = lr.node(t, "Attribute")
    a.attribute_name = "aw_garment_rest"
    xyz = a.outputs["Vector"]

    def noise(freq, stretch):
        n = lr.node(t, "VectorMath")
        n.operation = "MULTIPLY"
        setv(n.inputs[0], xyz)
        n.inputs[1].default_value = stretch
        return lr.node(
            t, "TexNoise", Vector=n.outputs[0], Scale=freq, Detail=3.0, Roughness=0.65
        ).outputs["Fac"]

    large = noise(31.0 if skin else 23.0, (1.0, 1.0, 1.32))
    fibre = noise(330.0 * tooth, (1.0, 1.0, 1.0) if skin else (1.72, 1.9, 0.51))
    streak = noise(103.0 * tooth, (1.0, 1.0, 0.32) if metal else (0.85, 0.98, 1.74))
    low, high = (0.76 * wear, 1.36 * wear)
    field = add(
        lr.scale(t, large, high, 1.0 - (low + high) / 2), lr.scale(t, streak, low, 0.0)
    )
    base = lr.source(p.inputs["Base Color"]) if color is None else (*color, 1.0)
    tint = mix(base, field, 1.0)
    micro = add(lr.scale(t, fibre, 0.65, 0), lr.scale(t, streak, 0.35, 0))
    r = add(rough, lr.scale(t, large, 0.31, -0.155))
    if seams:
        a = lr.node(t, "Attribute")
        a.attribute_name = "aw_garment_seam"
        raised = a.outputs["Fac"]
        tint = mix(tint, lr.scale(t, raised, 0.84, 1.0), 1.0)
        r = add(r, lr.scale(t, raised, -0.10, 0))
    setv(p.inputs["Base Color"], tint)
    setv(p.inputs["Roughness"], r)
    p.inputs["Sheen Weight"].default_value = sheen
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = 0.28
    p.inputs["Specular IOR Level"].default_value = 0.43 if skin else 0.32
    if skin:
        p.inputs["Metallic"].default_value = 0.0
    normal = p.inputs["Normal"]
    b = lr.node(
        t, "Bump", Height=micro, Strength=0.38, Distance=0.00036 if skin else 0.00024
    )
    if normal.is_linked:
        t.links.new(lr.source(normal), b.inputs["Normal"])
    if seams:
        b = lr.node(
            t,
            "Bump",
            Height=raised,
            Strength=0.56,
            Distance=0.0019,
            Normal=b.outputs[0],
        )
    t.links.new(b.outputs[0], normal)
    mat["aw_street"] = True


def seam_band(distance, width):
    # A recessed channel with twin rolled edges on either side.
    d = np.abs(distance) / width
    return 0.92 * np.exp(-(((d - 1.0) / 0.48) ** 2)) - 0.81 * np.exp(-((d / 0.56) ** 2))


def finish_panels(body, binding, *, shirt, skirt):
    """Build fabric relief and bound hems in existing shell islands."""
    m = body.data
    ids = slots(m)
    p = bind_coordinates(m)
    q = p.copy()
    f = np.zeros(len(p))
    n = array(m.vertices, "normal")
    for i in [skirt, shirt]:
        take = ids[i]
        x, y, z = p[take].T
        t = (z - z.min()) / np.ptp(z)
        if i == skirt:
            a = np.arctan2(y - 0.5 * (y.max() + y.min()), x - 0.5 * (x.max() + x.min()))
            # Low frequency uneven drape of the hem, easing into pleat roots.
            q[take, 2] += 0.007 * (1.0 - t) ** 2 * np.sin(6 * a + 1.27 * np.sin(3 * a))
            q[take, :2] += (0.008 * (1.0 - t) ** 1.5)[:, None] * unit(
                p[take, :2] - np.median(p[take, :2], axis=0)
            )
            f[take] = seam_band(z - z.min() - 0.008, 0.0027) + 0.52 * seam_band(
                t - 0.77, 0.021
            )
        else:
            center = 0.5 * (x.max() + x.min())
            u = np.abs(x - center) / (np.ptp(x) * 0.5)
            w = gate((u - 0.18) / 0.55) * gate(t / 0.075) * gate((0.6 - t) / 0.3)
            wave = (
                z
                - z.min()
                + 0.014 * np.sin(21 * x + 20 * y)
                + 0.25 * (u - 0.53) ** 2 * 0.05
            )
            relief = np.sin(wave * 213 + 1.4 * np.cos(wave * 74)) + 0.5 * np.sin(
                wave * 344
            )
            q[take] += n[take] * (0.00185 * w * relief)[:, None]
            f[take] = seam_band(z - z.min() - 0.009, 0.0027) + gate(
                (0.71 - t) / 0.2
            ) * seam_band(
                np.abs(x - center) - (0.58 - 0.13 * t) * np.ptp(x) * 0.5, 0.002
            )
    delta = q - p
    if m.shape_keys:
        for key in m.shape_keys.key_blocks:
            key.data.foreach_set(
                "co", np.float32(array(key.data, "co") + delta).ravel()
            )
    m.vertices.foreach_set("co", np.float32(q).ravel())
    rest_field(m, q, f)
    for ob in binding:
        if ob:
            rest_field(ob.data, bind_coordinates(ob.data))
    m.update()
    return ids


def cargo(rig, leg, pieces, *, folds=0.005, seed=44):
    """Fit independent pocket shells, knee darts and piping in carrier space."""
    from .wardrobe_balance import trouser_fit

    trouser_fit(leg, rig, seat=1.0, hem=1.0, folds=folds, seed=seed)
    p = bind_coordinates(leg.data)
    x, y, z = p.T
    a = np.linspace(z.min(), z.max(), 35)
    idx = np.searchsorted(a[1:-1], z)
    count = np.bincount(idx)
    knots = (a[1:] + a[:-1]) * 0.5

    def origin(v):
        return np.interp(
            z, knots[count > 0], (np.bincount(idx, v) / np.maximum(count, 1))[count > 0]
        )

    # Derive the outer stripe from the instantaneous section centre.
    dy = y - origin(y)
    side = np.sign(x.mean())
    seam = seam_band(dy, 0.005) * gate((x - origin(x)) * side / 0.048)
    knee = rig.data.bones["shin_fk." + ("L" if side > 0 else "R")].head_local.z
    z0 = transform(
        leg.matrix_world.inverted() @ rig.matrix_world, np.array([[0, 0, knee]])
    )[0, 2]
    for d in [-1.0, 1.0]:
        seam += 0.63 * seam_band(
            z - z0 - 0.063 * d + 0.032 * dy + 0.015 * np.sin(x * 27.0), 0.0035
        )
    rest_field(leg.data, p, seam)
    if not pieces:
        return
    import bmesh

    block = bind_coordinates(pieces[0].data)
    warp = pocket_field(p, block)
    for i, ob in enumerate(pieces):
        mesh = ob.data
        if mesh.users > 1:
            mesh = ob.data = mesh.copy()
        bm = bmesh.new()
        bm.from_mesh(mesh)
        # Split broad flats so fitting to the thigh bends the front and flap.
        bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=5, use_grid_fill=True)
        bm.to_mesh(mesh)
        bm.free()
        m = leg.matrix_world.inverted() @ ob.matrix_world
        v = transform(m, bind_coordinates(mesh))
        vmin, vmax = v.min(0), v.max(0)
        width = np.minimum(v[:, 1:] - vmin[1:], vmax[1:] - v[:, 1:]).min(1)
        fitted = warp(v)
        mesh.vertices.foreach_set(
            "co", np.float32(transform(m.inverted(), fitted)).ravel()
        )
        rest_field(mesh, v, seam_band(width - 0.008, 0.004))
        mesh.update()
        ob.data.materials[0] = leg.active_material.copy()
        ob.data.materials[0]["aw_street"] = False
        material(
            ob.active_material,
            color=(0.026, 0.032, 0.04) if i == 0 else (0.019, 0.021, 0.024),
            sheen=0.19 if i <= 1 else 0.11,
            rough=0.59,
            wear=0.41,
            seams=True,
        )
        ob.modifiers.new("Fabric radius", "SUBSURF").render_levels = 1


def footwear(ob):
    """Add tension lines over the vamp, preserve the toe box and the sole."""
    p = bind_coordinates(ob.data)
    v = p - p.mean(0)
    a = np.argmax(np.ptp(v[:, :2], axis=0))
    axis = v[:, a]
    axis = (axis - axis.min()) / np.ptp(axis)
    z = (p[:, 2] - p[:, 2].min()) / np.ptp(p[:, 2])
    if np.median(axis[z > 0.7]) < 0.5:
        axis = 1.0 - axis
    flex = (
        gate(z / 0.18)
        * gate((0.58 - z) / 0.19)
        * np.exp(-(((axis - 0.375) / 0.14) ** 2))
    )
    relief = flex * np.sin(90 * axis + 6 * z) * 0.0028
    q = p + array(ob.data.vertices, "normal") * relief[:, None]
    ob.data.vertices.foreach_set("co", np.float32(q).ravel())
    seam = seam_band(axis - 0.209 - z * 0.13, 0.012) * gate(z / 0.075) + seam_band(
        z - 0.075, 0.017
    )
    rest_field(ob.data, p, seam)
    ob.data.update()
    ob.modifiers.new("Vamp roll", "SUBSURF").render_levels = 1
    material(
        ob.active_material,
        color=(0.047, 0.035, 0.029),
        rough=0.385,
        wear=0.58,
        sheen=0.036,
        skin=True,
        seams=True,
        coat=0.17,
    )
