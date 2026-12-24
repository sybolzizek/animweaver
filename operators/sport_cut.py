"""Articulated, metric sports separates for an upright MakeHuman A pose.

Uses the sewn block's armholes and paper coordinates. Roomy trouser legs meet
along a sewn rise instead of an overlapping pair of capped cylinders. A skin
query protects the rest fit. Compression is a sculptural fabric finish, not
a collision simulation. Units are native metres, before the assembly root.
"""

import numpy as np
from numpy import sin, cos, pi, exp
from . import freeform as ff, sleeved_cut, cloth_finish, textile, costume_bind
from .pattern_cut import section
from .fitted_streetwear import gate
from .sleeved_cut import unit


def jacquard(name, colors, *, repeat=0.044, size=512, seed=11):
    """Twill interlacing with a staggered lozenge and four-petal repeat."""
    rng = np.random.default_rng(seed)
    v, u = np.indices((size, size), dtype=float) / size

    def thread(t, width):
        return np.exp(-((t / width) ** 2))

    x, y = (u + v + 0.5) % 1 - 0.5, (v - u + 0.5) % 1 - 0.5
    box = np.maximum(abs(x), abs(y))
    field = thread(box - 0.465, 0.014) * 0.75 + thread(box - 0.415, 0.008) * 0.38
    dist = np.sqrt(x * x + y * y)
    petal = thread(
        ((abs(x) - 0.118) / 0.081) ** 2 + ((abs(y) - 0.118) / 0.081) ** 2, 0.72
    )
    ax, ay = np.maximum(abs(x), abs(y)), np.minimum(abs(x), abs(y))
    leaf = thread(abs(ax - 0.26) + 1.58 * ay, 0.064)
    flower = (
        petal + 0.84 * leaf + thread(dist, 0.065) + 0.50 * thread(dist - 0.336, 0.009)
    )
    braid = thread((abs(ax - 0.42) + abs(ay - 0.415)) - 0.063, 0.015)
    alt = ((u + v + 0.5) // 1 + (v - u + 0.5) // 1) % 2
    frame = (
        thread(box - 0.190, 0.034)
        + 0.88 * thread(box - 0.118, 0.013)
        + thread(box, 0.073)
    )
    weave = (
        0.5
        + 0.25 * cos(2 * pi * (u * 118 + v * 12))
        + 0.25 * sin(2 * pi * (v * 140 - u * 14))
    )
    speck = rng.random(u.shape) - 0.5
    mask = np.clip(flower * (1 - alt) + frame * alt + field * 0.58 + braid * 0.55, 0, 1)
    rgb = np.stack(
        (
            0.01 + mask * (0.96 + 0.55 * weave) + 0.38 * speck,
            0.12 + 0.36 * mask + 0.1 * weave + 0.36 * speck,
            weave * 0.68 + speck * 0.32 + 0.2,
        ),
        -1,
    )
    m = textile.textile(
        name, rgb, *colors, roughness=0.455, sheen=0.088, relief=0.00084
    )
    m.diffuse_color = (*colors[0], 1)
    n = m.node_tree
    bs = n.nodes.get("Principled BSDF")
    bs.inputs["Sheen Tint"].default_value = (*colors[0], 1)
    bs.inputs["Specular Tint"].default_value = (1.0, 0.85, 0.38, 1)
    # Fine, nonrepeating value variation in the weft and pigment.
    nc = n.nodes.new("ShaderNodeTexNoise")
    nc.inputs["Scale"].default_value = 8.0
    nc.inputs["Detail"].default_value = 4.0
    nc.inputs["Roughness"].default_value = 0.78
    coords = n.nodes.new("ShaderNodeTexCoord")
    n.links.new(coords.outputs["UV"], nc.inputs["Vector"])
    tone = n.nodes.new("ShaderNodeValToRGB")
    tone.color_ramp.elements[0].position = 0.19
    tone.color_ramp.elements[0].color = (0.28, 0.2, 0.12, 1)
    tone.color_ramp.elements[1].position = 0.74
    n.links.new(nc.outputs[0], tone.inputs[0])
    tint = n.nodes.new("ShaderNodeMixRGB")
    tint.blend_type = "MULTIPLY"
    tint.inputs[0].default_value = 0.86
    n.links.new(bs.inputs[0].links[0].from_socket, tint.inputs[1])
    n.links.new(tone.outputs[0], tint.inputs[2])
    n.links.new(tint.outputs[0], bs.inputs[0])
    m["repeat_metres"] = repeat
    return m


def material(name, color, rough=0.5, metal=0.0):
    import bpy

    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bs = m.node_tree.nodes.get("Principled BSDF")
    m.diffuse_color = (*color, 1)
    bs.inputs["Base Color"].default_value = m.diffuse_color
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Metallic"].default_value = metal
    return m


def _arc(x):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=-1))]


def _crease(z, a, folds):
    r = np.zeros(np.broadcast_shapes(z.shape, a.shape))
    for c, phi, span, tilt, width, depth in folds:
        da = np.arctan2(sin(a - phi), cos(a - phi))
        d = (z - c - tilt * da) / width
        r += depth * exp(-0.5 * ((da / span) ** 2 + d**2)) * (1 - d**2)
    return r


def _uv(p):
    r = np.median(np.linalg.norm(np.diff(p, axis=0), axis=2), axis=1)
    c = np.median(np.linalg.norm(np.diff(p, axis=1), axis=2), axis=0)
    return np.stack(np.meshgrid(np.r_[0, c.cumsum()], np.r_[0, r.cumsum()]), -1)


class Fit:
    def __init__(
        self,
        body,
        rig,
        *,
        silk,
        lining=(0.74, 0.61, 0.52),
        cord=(0.33, 0.014, 0.012),
        seed=42,
    ):
        import bpy
        from mathutils.bvhtree import BVHTree
        from mathutils.kdtree import KDTree

        self.rig = rig
        self.body = body
        self.seed = seed
        self.collection = bpy.data.collections.new("Atelier | Separates")
        bpy.context.scene.collection.children.link(self.collection)
        self.silk = silk
        self.hem = textile.cotton("Twill • contrast", lining)
        self.hem.diffuse_color = (*lining, 1)
        self.cord = material("Braided cords", cord, 0.62)
        self.cord.node_tree.nodes.get("Principled BSDF").inputs[
            "Specular IOR Level"
        ].default_value = 0.18
        self.metal = material("Burnished hardware", (0.64, 0.354, 0.098), 0.29, 0.82)
        self.thread = material("Welt", np.array(silk.diffuse_color[:3]) * 0.64, 0.62)
        bpy.context.view_layer.update()
        ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        p = np.empty(3 * len(ev.data.vertices), "f")
        ev.data.vertices.foreach_get("co", p)
        self.skin = p.reshape(-1, 3).astype(float)
        self.tree = BVHTree.FromPolygons(
            self.skin.tolist(), [list(f.vertices) for f in ev.data.polygons]
        )
        sub = body.modifiers
        state = [m.show_viewport for m in sub]
        try:
            for m in sub:
                if m.type == "SUBSURF":
                    m.show_viewport = False
            bpy.context.view_layer.update()
            raw = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
            self.kd = KDTree(len(raw.data.vertices))
            self.names = [
                g.name for g in body.vertex_groups if g.name in rig.data.bones
            ]
            weights = np.zeros((len(raw.data.vertices), len(self.names)), dtype="f")
            lut = {
                g.index: self.names.index(g.name)
                for g in body.vertex_groups
                if g.name in self.names
            }
            for i, v in enumerate(raw.data.vertices):
                self.kd.insert(v.co, i)
                for w in v.groups:
                    if w.group in lut:
                        weights[i, lut[w.group]] = w.weight
            self.kd.balance()
            self.weights = weights
        finally:
            for m, a in zip(sub, state):
                m.show_viewport = a
            bpy.context.view_layer.update()
        self.h = self.joint("spine04")[2]
        self.shoulder = self.joint("upperarm01.L")[0]
        self.scale = self.h / 0.94
        self.items = []

    def joint(self, name):
        return np.asarray(self.rig.data.bones[name].head_local[:])

    def protect(self, grid, clearance=0.005):
        """Diffuse contact offsets across a fabric chart, retaining the gap."""
        target = grid.copy()
        for _ in range(2):
            delta = np.zeros_like(grid)
            for i, x in enumerate(target.reshape(-1, 3)):
                q, n, _, d = self.tree.find_nearest(x, 0.045)
                if q is None:
                    continue
                t = np.dot(x - np.array(q), n)
                if t < clearance:
                    delta.reshape(-1, 3)[i] = np.array(n) * (clearance - t)
            sm = delta.copy()
            for k in range(4):
                a = np.pad(sm, ((1, 1), (1, 1), (0, 0)), mode="edge")
                sm = (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]) * 0.25
            target += 0.54 * delta + 0.62 * sm
        return target

    def bind(self, obj, p):
        # Project the same smoothed weight field onto every band and stitched edge.
        wt = np.empty((len(p), len(self.names)), "f")
        for base in range(0, len(p), 1200):
            near = np.asarray(
                [
                    [(i, d) for _, i, d in self.kd.find_n(x, 14)]
                    for x in p[base : base + 1200]
                ]
            )
            idx = near[:, :, 0].astype(int)
            d = near[:, :, 1] ** 2
            f = exp(-(d - d[:, :1]) / 0.00076)
            wt[base : base + len(f)] = np.einsum(
                "ij,ijk->ik", f / f.sum(1, keepdims=True), self.weights[idx]
            )
        wt[wt < 0.005] = 0
        costume_bind.bind(
            obj,
            self.rig,
            {name: wt[:, j] for j, name in enumerate(self.names) if np.any(wt[:, j])},
        )

    def mesh(self, name, p, f, m, uv=None, thickness=0.0, smooth=0, weld=False):
        import bpy
        import bmesh

        p = np.asarray(p, float).reshape(-1, 3)
        if not np.isfinite(p).all():
            raise ValueError(name)
        me = bpy.data.meshes.new(name)
        me.from_pydata(p.tolist(), [], list(f) if isinstance(f, list) else f.tolist())
        me.update()
        if uv is not None:
            me.uv_layers.new().data.foreach_set(
                "uv", (uv / m.get("repeat_metres", 1.0)).astype("f").ravel()
            )
        if weld:
            bm = bmesh.new()
            bm.from_mesh(me)
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=0.000055)
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            bm.to_mesh(me)
            bm.free()
            me.update()
            p = np.array([v.co[:] for v in me.vertices])
        ob = bpy.data.objects.new(name, me)
        self.collection.objects.link(ob)
        ob.parent = self.rig.parent
        ob.matrix_basis = self.rig.matrix_basis.copy()
        me.materials.append(m)
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        self.bind(ob, p)
        if smooth:
            s = ob.modifiers.new("Tailor finish", "SUBSURF")
            s.levels = s.render_levels = smooth
        if thickness:
            s = ob.modifiers.new("Cloth gauge", "SOLIDIFY")
            s.thickness = thickness
            s.offset = 0
            if m == self.silk and not name.startswith("Slacks"):
                me.materials.append(self.hem)
                s.material_offset = 1
        if m == self.silk and name.startswith("Zip layer"):
            support = ob.modifiers.new("Skin envelope", "SHRINKWRAP")
            support.target = self.body
            support.wrap_method = "NEAREST_SURFACEPOINT"
            support.wrap_mode = "OUTSIDE"
            support.offset = 0.006
            ob.modifiers.move(len(ob.modifiers) - 1, len(ob.modifiers) - 2)
        self.items.append(ob)
        return ob

    def panels(self, name, grids, m, thickness=0.002, smooth=1):
        ps = []
        fs = []
        us = []
        offset = 0
        for g, flip, uv in grids:
            p, f, _ = ff.sheet(g)
            if flip:
                f = f[:, ::-1]
            if uv is None:
                uv = _uv(g)
            fs.append(f + offset)
            us.append(uv.reshape(-1, 2)[f])
            ps.append(p)
            offset += len(p)
        return self.mesh(
            name,
            np.vstack(ps),
            np.vstack(fs),
            m,
            np.vstack(us),
            thickness,
            smooth,
            True,
        )

    def cordage(self, name, lines, m, n=9):
        p = []
        f = []
        i = 0
        a = np.arange(n) * 2 * pi / n
        for line, radius in lines:
            q, faces = ff.sweep(line, radius, radius, section=np.c_[cos(a), sin(a)])
            f.extend(tuple(np.asarray(face) + i) for face in faces)
            p.append(q)
            i += len(q)
        return self.mesh(name, np.vstack(p), f, m)

    def trousers(
        self,
        *,
        turned_up=(0.54, 0.225),
        waist_rise=0.044,
        thigh_ease=0.016,
        flare=0.014,
        stack=0.011,
        width=0.010,
    ):
        """Draft to two independent, gathered cuff heights measured up the shin."""
        h = self.h
        sc = self.scale
        hip = self.joint("upperleg01.L")[2]
        belt = h + 0.009 * sc
        top = h + waist_rise * sc
        lo, hi = section(
            self.skin, belt, 0.008, xlim=(-1.30 * self.shoulder, 1.30 * self.shoulder)
        )
        rx = (hi[0] - lo[0]) * 0.5 + width * sc + 0.003 * sc
        ry = (hi[1] - lo[1]) * 0.5 + width * sc + 0.005 * sc
        cy = 0.5 * (hi[1] + lo[1])
        crotch = hip - 0.171 * sc
        full = hip - 0.059 * sc
        # Use separate arcs for saddle and seat. At the cut intersection the
        # inner leg loop opens continuously into the centre front/back seams.
        grids = []
        bands = []
        welts = []
        n = 88
        u = np.linspace(-1, 1, n + 1)[None]
        a = u * pi
        for side, s, rise in zip(["L", "R"], [1, -1], turned_up):
            rng = np.random.default_rng(self.seed + (s + 1) * 4)
            knee = self.joint("lowerleg01." + side)[2]
            ankle = self.joint("foot." + side)[2]
            low = ankle + rise * (knee - ankle)
            hem = low + sc * 0.031
            leg = self.skin[
                (self.skin[:, 0] * s > 0) & (self.skin[:, 0] * s < self.shoulder * 1.55)
            ]

            def params(z):
                left, right = section(leg, z, 0.007)
                return (
                    abs((left[0] + right[0]) / 2),
                    (left[1] + right[1]) / 2,
                    *((right - left) / 2),
                )

            _, _, ex, ey = params(hem)
            narrow = max(ex, ey) + 0.007 * sc
            samples = np.linspace(hem, crotch, 22)
            stations = []
            for z in samples:
                x, y, w, d = params(z)

                body_clearance = max(w, d)
                desired = max(0.075 * sc, body_clearance + thigh_ease)
                desired += flare * exp(
                    -0.5 * ((z - hem - 0.064 * sc) / (0.079 * sc)) ** 2
                )
                # Leave extra length to bunch on the turned cuff.
                ext = 0.87 * desired + 0.13 * w
                depth = 0.86 * desired + 0.14 * d
                if z == hem:
                    ext = depth = narrow
                ext = min(x - 0.001, ext)
                stations.append([z, x, y, ext, depth])
            z = np.r_[np.linspace(hem, crotch, 118), np.linspace(crotch, top, 59)[1:]][
                :, None
            ]
            x, y, w, d = np.moveaxis(ff.profile(stations, z), -1, 0)
            b = gate((z - crotch + 0.065 * sc) / (0.065 * sc))
            w = w * (1 - b) + x * b
            theta = a * (1 - 0.5 * gate((z - crotch) / (0.088 * sc)))
            saddle = gate((z - crotch) / (full - crotch))
            front_y = np.interp(
                z[:, 0],
                [crotch, full, belt, top],
                [stations[-1][2], -0.006 * sc, cy, cy],
            )[:, None]
            seat_w = ff.profile(
                [
                    (crotch, stations[-1][1] * 2),
                    (hip - 0.109 * sc, 0.190 * sc),
                    (hip, 0.17 * sc),
                    (belt - 0.028 * sc, rx + 0.002 * sc),
                    (belt, rx),
                    (top, rx - 0.016 * sc),
                ],
                z,
            )[..., 0]
            seat_d = ff.profile(
                [
                    (crotch, stations[-1][-1]),
                    (hip - 0.065 * sc, 0.116 * sc),
                    (hip, 0.116 * sc),
                    (belt - 0.028 * sc, ry + 0.001 * sc),
                    (belt, ry),
                    (top, ry - 0.010 * sc),
                ],
                z,
            )[..., 0]
            trans = gate((z - crotch + 0.030 * sc) / (0.074 * sc))
            x = (1 - trans) * x + trans * seat_w * 0.5 * (1 - saddle)
            w = (1 - trans) * w + trans * seat_w * 0.5 * (1 + saddle)
            d = d * (1 - trans) + seat_d * trans
            y = y * (1 - trans) + front_y * trans
            # Preserve the centre seam while it lengthens from crotch to belt.
            cos_a = cos(theta)
            cx0 = cos(theta[:, -1:])
            # At the fork the medial seam follows the least arc.
            side_x = np.maximum(0, x + w * cos_a)

            correction = (x + w * cx0) * np.abs(u) ** 5
            side_x = np.where(z >= crotch, side_x - correction, side_x)
            side_x = np.maximum(side_x, 0)
            # Counter-rotating compression fields, with independent lands and
            # troughs. Local angular support avoids the stacked donut artefact.
            folds = []
            for j in range(5):
                level = hem + (0.021 + j * 0.042) * sc
                for ang in np.arange(4) * pi * 0.5:
                    folds.append(
                        (
                            level + rng.uniform(-0.014, 0.013) * sc,
                            ang + rng.uniform(-0.35, 0.35),
                            rng.uniform(0.61, 1.15),
                            rng.uniform(-0.033, 0.034) * sc,
                            rng.uniform(0.009, 0.018) * sc,
                            stack * (1.28 - 0.17 * j) * sc,
                        )
                    )
            for j in range(17):
                folds.append(
                    (
                        knee + rng.normal(0, 0.063) * sc,
                        rng.uniform(-pi, pi),
                        rng.uniform(0.39, 0.94),
                        rng.uniform(-0.087, 0.087) * sc,
                        rng.uniform(0.012, 0.024) * sc,
                        rng.uniform(-0.009, 0.014) * sc,
                    )
                )
            drift = a + 0.19 * sin(11 * z + 2 * a) + 0.12 * sin(a - 7 * z) + 0.45 * s
            r = _crease(z, a, folds)
            r += (
                0.0024 * sin(7 * drift + 14 * z)
                + 0.0018 * sin(12 * a + 11 * z + 1.3 * cos(3 * a + 17 * z))
                + 0.0012 * sin(19 * a - 17 * z + 2.0 * cos(5 * a + 26 * z))
            ) * sc
            r += (
                0.005
                * sc
                * exp(-0.5 * ((z - (belt - 0.1 * sc)) / (0.091 * sc)) ** 2)
                * (
                    sin(10 * a + 7 * z + 1.4 * sin(2 * a - 6 * z))
                    + 0.46 * cos(17 * a - 7 * z + 0.9 * cos(4 * a))
                )
            )
            r *= gate((z - hem) / (0.021 * sc)) * gate(
                (belt - z - 0.017 * sc) / (0.066 * sc)
            )
            r *= 1 - gate((abs(u) - 0.74) / 0.24) * gate(
                (z - crotch + 0.112 * sc) / (0.106 * sc)
            )
            hdrop = gate((z - hem) / (0.035 * sc)) * gate((belt - z) / (0.074 * sc))
            hdrop = hdrop * (
                1
                - gate((abs(u) - 0.51) / 0.24)
                * gate((z - crotch + 0.137 * sc) / (0.1 * sc))
            )
            height = z + hdrop * (
                0.005 * sc * sin(4 * a + 19 * z) + 0.006 * sc * sin(2 * a - 13 * z)
            )
            outer_x = side_x + r * cos(theta)
            p = np.stack([s * outer_x, y + (d + r) * sin(theta), height], -1)
            # Smooth saddle tension across the inseam. Between the legs the
            # fabric takes a minimum depth rather than clinging to the body.
            across = exp(-((p[..., 0] / (0.077 * sc)) ** 2))
            low_end = gate((z - crotch + 0.115 * sc) / (0.183 * sc))
            front = gate(-(p[..., 1] + 0.024 * sc) / (0.050 * sc))
            rear = gate((p[..., 1] - 0.017 * sc) / (0.042 * sc))
            p[..., 1] += (
                across
                * low_end
                * (
                    np.minimum(0, -0.123 * sc - p[..., 1]) * front
                    + np.maximum(0, 0.089 * sc - p[..., 1]) * rear
                )
            )
            # Relax the lower front cross-sections into hung folds rather
            # than shrink-wrapping the groin or generating a radial dimple.
            b = gate((z - 0.565 * sc) / (0.133 * sc)) * gate((belt - z) / (0.12 * sc))
            q = (
                gate((-0.017 * sc - p[..., 1]) / (0.068 * sc))
                * b
                * gate((0.138 * sc - abs(p[..., 0])) / (0.076 * sc))
            )
            a0 = p[..., 0] / sc
            y0 = (
                -0.128 * sc
                + 0.018 * sc * (a0 / 0.14) ** 2
                + 0.003 * sc * cos(115 * a0 + 6 * z) * sin(13 * z)
            )
            p[..., 1] += q * (y0 - p[..., 1]) * 0.85
            # Equalize arc spacing through the fork to avoid reversed cloth
            # gauge on sharp joins between the two leg sections.
            contact = gate((z - crotch + 0.107 * sc) / (0.124 * sc)) * gate(
                (full - z) / (0.05 * sc)
            )
            for _ in range(7):
                d = (p[:, 2:] + p[:, :-2]) * 0.5 - p[:, 1:-1]
                p[:, 1:-1] += d * contact[..., None] * 0.82
            p = self.protect(p, 0.0048 * sc)
            # Join the inseam below the saddle and the corresponding opposite
            # half above. Keep the cloth-grain cut in UV coordinates.
            p[z[:, 0] >= crotch, 0, 0] = p[z[:, 0] >= crotch, -1, 0] = 0
            p[z[:, 0] < crotch, -1] = p[z[:, 0] < crotch, 0]
            uv = np.stack(np.broadcast_arrays((u + 1) * 0.296 * sc, z * 1.12), -1)
            grids.append((p, s == 1, uv))
            welts.append(
                (p[:-5, n // 2, :] + np.array([[s * 0.0009, 0, 0]]), 0.00155 * sc)
            )
            for offset in (-1, 1):
                welts.append(
                    (
                        p[:-5, n // 2 + offset, :] + np.array([[s * 0.001, 0, 0]]),
                        0.00052 * sc,
                    )
                )
            zc = np.linspace(low, hem + 0.008 * sc, 11)[:, None]
            x0, y0, _, _ = params(low)
            rr = (narrow - 0.001 * sc) + 0.0018 * sc * sin(
                pi * (zc - low) / (0.039 * sc)
            ) * cos(a * 38) * 0.3
            c = np.stack(
                [s * (x0 + rr * cos(a)), y0 + (rr + 0.002 * sc) * sin(a), zc + 0 * a],
                -1,
            )
            bands.append((self.protect(c, 0.004 * sc), s == 1, None))
        for col in [0, -1]:
            both = (grids[0][0][117:, col] + grids[1][0][117:, col]) * 0.5
            both[:, 0] = 0
            for grid, _, _ in grids:
                grid[117:, col] = both
        lower = self.panels("Slacks • stitched rise", grids, self.silk, 0.0015 * sc)
        fold = lower.vertex_groups.new(name="Fork continuity")
        for v in lower.data.vertices:
            x, y, z = v.co
            if abs(x) < 0.064 * sc and abs(z - crotch) < 0.093 * sc:
                f0 = max(
                    0.0,
                    min(
                        1.0,
                        (0.064 - abs(x / sc)) / 0.022,
                        (0.093 - abs(z - crotch) / sc) / 0.04,
                    ),
                )
                fold.add([v.index], f0, "REPLACE")
        relax = lower.modifiers.new("Saddle continuity", "SMOOTH")
        relax.iterations = 20
        relax.factor = 0.68
        relax.vertex_group = fold.name
        lower.modifiers.move(len(lower.modifiers) - 1, 1)
        self.panels("Slacks • independent cuffs", bands, self.hem, 0.004 * sc)
        self.cordage("Slacks • outer leg piping", welts, self.thread)
        # Internal waistband and a turned, topstitched lip
        waist = []
        stitch = []
        for grid, flip, _ in grids:
            band = grid[-7:].copy()
            v = np.linspace(0, 1, len(band))[:, None]
            rise = 0.0025 * sc * v
            radial = band.copy()
            radial[..., 1] -= cy
            radial[..., 2] = 0
            band += (
                unit(radial) * (0.0055 * sc + 0.0006 * sc * cos(2 * pi * v))[..., None]
            )
            band[..., 2] += rise
            waist.append((band, flip, None))
            stitch.append((band[-2] + unit(radial[-2]) * 0.002 * sc, 0.0007 * sc))
        self.panels("Slacks • waistband", waist, self.hem, 0.004 * sc)
        self.cordage("Slacks • waist seam", stitch, self.hem)
        return dict(
            waist_z=float(belt),
            waist_y=float(cy),
            waist_rx=float(rx),
            waist_ry=float(ry),
        )

    def jacket(
        self,
        *,
        crop=0.261,
        opening=0.090,
        cuff=0.042,
        drop=0.002,
        sleeve_ease=0.003,
        folds=0.008,
        ease=0.017,
        strings=0.116,
        hood=0.098,
        lining=0.028,
    ):
        """Turn a fitted set-in-sleeve block into an open cropped zip layer.

        All trim follows the refined chart. Both fronts share shoulder edges
        with the back. Sleeve compression uses the elbow's arc-length location.
        """
        sc = self.scale
        joints = {"neck": self.joint("neck01")}
        for side in "LR":
            joints[side] = [
                self.joint(n + "." + side)
                for n in ("upperarm01", "lowerarm01", "wrist")
            ]
        block, split = sleeved_cut.block(
            self.skin,
            joints,
            ease=ease * sc,
            drop=drop * sc,
            length=crop * sc,
            cuff=cuff * sc,
            set_in=True,
        )
        panels = []
        facing = []
        welt = []
        zips = []
        glints = []
        cords = []
        tassels = []
        chains = {}
        fin = []
        ref = 3
        top = joints["neck"][2] - 0.014
        pit = top - self.shoulder * 1.21
        hem = top - crop * sc
        for s, side in [(1, "L"), (-1, "R")]:
            rng = np.random.default_rng(self.seed + 2 * s)
            A, B, C = joints[side]
            ext = np.linalg.norm(B - A) + np.linalg.norm(C - B) - 0.017
            elbow = np.linalg.norm(B - A)
            for name in ["front", "back", "sleeve"]:
                ids, flat, placed, _, _ = block.parts[name + side]
                g = placed.reshape(*ids.shape, 3)
                yz = flat.reshape(*ids.shape, 3)[:, :, :2]
                if name == "front":
                    # Open the zip, retaining the original centre neckline
                    # immediately outside the collar notches.
                    start = split - 1
                    g = g[:, start:].copy()
                    yz = yz[:, start:].copy()
                    du = np.linspace(0, 1, g.shape[1])[None]
                    dz = gate((g[..., 2] - pit) / (0.166 * sc))
                    arc = g[:, 0:1, 0] * s
                    field = (1 - du) ** 2
                    g[..., 0] += s * (opening * sc - arc) * (1 - dz) * field
                if name != "sleeve":
                    cinch = gate((pit - g[..., 2]) / (pit - hem))
                    g[..., 0] *= 1 - 0.162 * cinch
                    g[..., 1] *= 1 - 0.074 * cinch
                p = cloth_finish.refine(g, ref)
                uv = cloth_finish.refine(yz, ref)
                # Roll the square shoulder block gently over the acromion.
                arm_x = abs(p[..., 0])
                shoulder = gate((arm_x - self.shoulder * 0.47) / (self.shoulder * 0.78))
                p[..., 2] -= (
                    0.028 * sc * shoulder * gate((p[..., 2] - pit) / (0.211 * sc))
                )
                t, w = np.meshgrid(
                    np.linspace(0, 1, len(p)),
                    np.linspace(0, 1, p.shape[1]),
                    indexing="ij",
                )
                if name == "sleeve":
                    a = (2 * w - 1) * pi
                    loc = t * ext
                    theta = a + 0.23 * sin(9 * t + 3 * a) - s * 0.28
                    ridges = []
                    for j in range(5):
                        for phi in [0, 1.75, -1.75, pi]:
                            ridges.append(
                                (
                                    elbow
                                    + (0.041 * (j - 2) + rng.normal(0, 0.01)) * sc,
                                    phi + rng.uniform(-0.5, 0.5),
                                    rng.uniform(0.6, 1.34),
                                    sc * rng.uniform(-0.037, 0.037),
                                    sc * rng.uniform(0.008, 0.019),
                                    folds * sc * rng.uniform(0.4, 1.22),
                                )
                            )
                    for j in range(14):
                        ridges.append(
                            (
                                rng.uniform(0.21, 0.85) * ext,
                                rng.uniform(-pi, pi),
                                rng.uniform(0.45, 1.0),
                                rng.uniform(-0.052, 0.052) * sc,
                                rng.uniform(0.008, 0.021) * sc,
                                rng.uniform(-0.006, 0.007) * sc,
                            )
                        )
                    relief = _crease(loc, theta, ridges)
                    relief += (
                        0.0021 * sc * sin(7 * theta + 11 * t) * sin(4 * a - 17 * t)
                    )
                    relief += (
                        0.0011
                        * sc
                        * cos(9 * theta - 31 * t + 0.3 * cos(5 * a + 19 * t))
                    )
                    center = p[:, :-1].mean(1)[:, None]
                    spoke = unit(p - center)
                    amplitude = gate(t / 0.19) * gate((0.91 - t) / 0.12)
                    p += spoke * ((relief + sleeve_ease * sc) * amplitude)[..., None]
                    # Slight flare at the wrist. The cuff is turned out, and
                    # carries two edge seams and a dark-gold piping below.
                    p -= (
                        spoke
                        * (
                            0.009
                            * sc
                            * gate((t - 0.58) / 0.25)
                            * gate((1.0 - t) / 0.12)
                        )[..., None]
                    )
                    p += spoke * (0.002 * sc * gate((t - 0.80) / 0.18))[..., None]
                    p = self.protect(p, 0.011 * sc)
                    p[:, -1] = p[:, 0]
                    iv = np.flatnonzero(loc[:, 0] >= ext - 0.064 * sc)[0]
                    ring = p[iv:] + 0.004 * sc * unit(
                        p[iv:] - p[iv:, :-1].mean(1)[:, None]
                    )
                    d = unit((p[-1] - p[-3]).mean(0))
                    ring[-2] += d * 0.003 * sc
                    ring[-1] += d * 0.008 * sc
                    facing.append((ring, s < 0, None))
                    for ix in (1, len(ring) - 2):
                        v = ring[ix]
                        fin.append((v + unit(v - v.mean(0)) * 0.002 * sc, 0.00076 * sc))
                    welt.append((ring[0], 0.00145 * sc))
                    panels.append((p, s < 0, uv))
                    welt.append((p[:, int(0.16 * p.shape[1])], 0.0011 * sc))
                    continue
                # Drape and tension lines disappear at all seam boundaries.
                ease_mask = (
                    gate(np.minimum(w, 1 - w) / 0.15)
                    * gate(t / 0.14)
                    * gate((1 - t) / 0.24)
                )
                az = s * np.arctan2(abs(p[..., 0]), abs(p[..., 1]))
                z = p[..., 2] - hem
                ripple = 0.0036 * sin(15 * az + 13 * z + 0.8 * sin(14 * z - 3 * az))
                ripple += 0.0016 * sin(27 * az - 47 * z) * cos(37 * z + 6 * az)
                ripple += (
                    0.0036
                    * sin(68 * z + 3 * az + sin(5 * az))
                    * gate((0.17 - z) / 0.095)
                )
                outward = p.copy()
                outward[..., 2] = 0
                p += unit(outward) * (ripple * ease_mask * sc)[..., None]
                # Enforce a directional chest/back envelope before the nearest
                # point query. This handles deeply recessed paper panels.
                f = -1 if name == "front" else 1
                lift = np.zeros(p.shape[:2])
                for ij in np.ndindex(lift.shape):
                    x, y, z = p[ij]
                    q = self.tree.ray_cast((x, 0.35 * f, z), (0, -f, 0))[0]
                    if q is not None:
                        lift[ij] = max(0.0, (q[1] - y) * f + 0.014 * sc)
                shift = lift.copy()
                for k in range(14):
                    a = np.pad(shift, ((1, 1), (1, 1)), mode="edge")
                    shift = (
                        a[1:-1, :-2] + a[1:-1, 2:] + a[:-2, 1:-1] + a[2:, 1:-1]
                    ) * 0.25
                p[..., 1] += (
                    f
                    * (0.42 * lift + 0.64 * shift)
                    * gate((1 - w) / 0.15)
                    * gate(t / 0.052)
                )
                p = self.protect(p, 0.010 * sc)
                flip = (name == "front") == (s < 0)
                panels.append((p, flip, uv))
                br = np.flatnonzero(p[:, 0, 2] < hem + lining * sc)[0]
                band = p[br:].copy()
                push = band.copy()
                push[..., 2] = 0
                band += unit(push) * 0.00265 * sc
                band[-1, :, 2] -= 0.002 * sc
                facing.append((band, flip, None))
                fin.append((band[2] + unit(push[2]) * 0.00165, 0.00067 * sc))
                if name == "front":
                    chain = p[:, 0, :]
                    chains[side] = chain
                    normal = np.array([[-0.3 * s, -1, 0]])
                    tape = p[:, :3].copy()
                    tape += 0.0029 * sc * normal
                    tape += np.linspace(-0.003 * sc * s, 0, 3)[
                        None, :, None
                    ] * np.array([1, 0, 0])
                    facing.append((tape, flip, None))
                    edge = tape[:, 0]
                    fin.append((edge + normal * 0.002 * sc, 0.00245 * sc))
                    fin.append((tape[:, -1] + normal * 0.001 * sc, 0.00089 * sc))
                    ar = _arc(edge)
                    for u in np.arange(0.002, ar[-1], 0.0046 * sc):
                        c = (
                            np.array([np.interp(u, ar, q) for q in edge.T])
                            + 0.0027 * sc * normal
                        )
                        zips.append(
                            (
                                c + s * sc * np.array([[-0.003, 0, 0], [0.001, 0, 0]]),
                                0.00123 * sc,
                            )
                        )
                    # Anchor loop to the chest, not the shoulder joint.
                    head = ff.sample_sheet(p, [0.125, 0.20])
                    head[1] -= 0.008 * sc
                    head[0] += s * 0.002 * sc
                    # A graded parabolic drop follows the measured front
                    # envelope, so a wider chest cannot hide the drawstrings.
                    knotline = ff.sample_sheet(
                        p, np.stack([np.linspace(0.125, 0.49, 32), np.full(32, 0.2)], 1)
                    )

                    along = np.linspace(0, 1, 51)
                    z = head[2] - strings * sc * along
                    y = (
                        np.minimum.accumulate(
                            np.interp(z, knotline[::-1, 2], knotline[::-1, 1])
                        )
                        - 0.010 * sc
                        - 0.005 * sc * along
                    )
                    x = head[0] + s * (0.007 * sin(along * 3) + 0.009 * along) * sc
                    line = np.stack((x, y, z), axis=-1)
                    for j in range(3):
                        phi = along * 12 * pi + 2 * j * pi / 3
                        cords.append(
                            (
                                line
                                + np.stack([cos(phi), sin(phi), phi * 0], -1)
                                * 0.0029
                                * sc,
                                0.00345 * sc,
                            )
                        )
                    end = line[-1]
                    ring = np.linspace(0, 2 * pi, 30)
                    for j in range(3):
                        pos = end + 0.001 * sc * np.array([0, 0, (j - 1) * 4])
                        cords.append(
                            (
                                pos
                                + sc
                                * np.stack(
                                    [
                                        0.009 * cos(ring),
                                        0.009 * sin(ring),
                                        0.003 * sin(ring + j),
                                    ],
                                    1,
                                ),
                                0.0048 * sc,
                            )
                        )
                    glints.append(
                        (
                            line[0]
                            + sc
                            * np.stack(
                                [
                                    0.010 * cos(ring),
                                    0.004 * sin(ring),
                                    0.010 * sin(ring),
                                ],
                                1,
                            ),
                            0.0022 * sc,
                        )
                    )
                    h = np.linspace(0, 1, 10)
                    for j in range(22):
                        dx, dy = rng.normal(0, 0.006, 2)
                        tip = np.stack(
                            [
                                dx * (0.55 + h),
                                dy * (0.55 + h),
                                -h * rng.uniform(0.029, 0.043),
                            ],
                            1,
                        )
                        tassels.append((end + tip * sc, 0.00235 * sc))
        # Projected cloth thickness and skin offsets can separate formerly
        # matched cap stations. Restore the exact common body/sleeve seam.
        for i in (0, 3):
            f, b, s = (panel[0] for panel in panels[i : i + 3])
            split_at = (len(s[0]) - 1) // 2
            mate = f.shape[1] - ref
            b[0, -mate:] = f[0, -mate:] = (b[0, -mate:] + f[0, -mate:]) * 0.5
            b[split_at:, -1] = f[split_at:, -1] = (
                b[split_at:, -1] + f[split_at:, -1]
            ) * 0.5
            s[0] = np.vstack((f[split_at::-1, -1], b[1 : split_at + 1, -1]))
        jacket = self.panels("Zip layer • set-in block", panels, self.silk, 0.002 * sc)
        group = jacket.vertex_groups.new(name="Armscye")
        for v in jacket.data.vertices:
            q = v.co
            if q.z > pit + 0.07 * sc and abs(q.x) > self.shoulder * 0.67:
                group.add([v.index], 1.0, "REPLACE")
        fair = jacket.modifiers.new("Armscye continuity", "SMOOTH")
        fair.factor = 0.60
        fair.iterations = 11
        fair.vertex_group = group.name
        jacket.modifiers.move(len(jacket.modifiers) - 1, 1)
        self.panels("Zip layer • turned bands", facing, self.hem, 0.003 * sc)
        self.cordage("Zip layer • piping", welt, self.thread)
        self.cordage("Zip layer • binding", fin, self.hem)
        self.cordage("Zip layer • zip teeth", zips, self.metal, 6)
        self.cordage("Zip layer • eyelets", glints, self.metal)
        self.cordage("Zip layer • drawstrings", cords + tassels, self.cord)
        self.cowl(chains, hood)

    def cowl(self, chains, hood):
        """Cut a rolled-back hood from lapel positions and nape height."""
        sc = self.scale
        neck = self.joint("neck01")
        root = chains["L"][0]
        length = abs(root[0])
        v, a = np.meshgrid(
            np.linspace(0, 1, 32), np.linspace(-pi, pi, 101), indexing="ij"
        )
        rear = 0.5 + 0.5 * cos(a)
        tip = abs(a / pi) ** 6
        spread = (1 - tip) * 0.064 + tip * 0.005
        # Open neck, double rolled lip. Spread toward the back.
        angle = a * 0.70
        x = (length + 0.009 * sc + sc * spread * gate(v / 0.91)) * sin(angle)
        x *= 1 + 0.23 * tip
        cy = 0.016 * sc
        y = cy + (0.070 * sc + 0.022 * sc * v + 0.061 * sc * rear * v) * cos(angle)
        y += tip * (
            float(chains["L"][3, 1]) - 0.013 * sc - cy - 0.074 * sc * cos(angle)
        )
        z = neck[2] - 0.005 * sc - (0.047 * tip + 0.011 * (1 - rear)) * sc
        z += 0.011 * sc * sin(v * 1.7 * pi) + 0.008 * sc * sin(v * 4 * pi + sin(4 * a))
        z -= hood * sc * (0.37 + 0.63 * rear) * (v**1.35)
        z -= sc * 0.047 * tip * v
        # Maintain a positive gap above the shoulder under a rolled edge.
        z += (
            sc
            * 0.026
            * gate((abs(x) - length) / (0.050 * sc))
            * exp(-0.5 * (y / (0.043 * sc)) ** 2)
        )
        y -= 0.019 * sc * v * tip
        p = self.protect(np.stack([x, y, z], -1), 0.005 * sc)
        self.panels(
            "Zip layer • folded hood", [(p, False, None)], self.silk, 0.0055 * sc
        )
        roll = p[:16].copy()
        lift = unit(np.stack([sin(angle[:16]), cos(angle[:16]), cos(pi * v[:16])], -1))
        roll += lift * 0.005 * sc
        self.panels(
            "Zip layer • nape lining", [(roll, False, None)], self.hem, 0.005 * sc
        )
        self.cordage("Zip layer • collar seam", [(roll[-1], 0.0017)], self.thread)
