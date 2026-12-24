"""Surface-bound cut panels, rolled tape, webbing and suspended hardware.

Use an evaluated, stable garment topology. The chart is measured from the
neckline with positive drop downwards. Coordinates are in nominal decimetres
(scaled with the wearer's bib width). Mesh geometry and sewing are built once.
"""

import numpy as np
from .textile import sweep, topstitch
from .surface_finish import triangles


class Bib:
    def __init__(self, points):
        q = np.asarray(points, float)
        if q.ndim != 2 or q.shape[1] != 3 or not np.isfinite(q).all():
            raise ValueError("Need a Z-up garment surface")
        x, y, z = q.T
        length = np.ptp(z)
        zone = (
            (z > z.max() - 0.37 * length)
            & (z < z.max() - 0.29 * length)
            & (y < np.median(y))
        )
        if zone.sum() < 20:
            raise ValueError("Incomplete chest support")
        left, right = np.quantile(x[zone], [0.01, 0.99])
        self.unit = (right - left) / 3.30
        self.origin = np.array([(left + right) / 2.0, 0.0, 0.0])
        center = (abs(x - self.origin[0]) < 0.17 * self.unit) & (
            y < np.median(y) - 0.05 * self.unit
        )
        self.origin[2] = z[center].max()
        q = (q - self.origin) / self.unit
        # Fit a fair depth field on the front shell. The hardware bridges
        # existing pleats, while bindings follow the actual cloth triangles.
        grid = np.full((310, 210), np.inf)
        i, j = np.rint((q[:, [0, 2]] * [1.0, -1.0] + [2.1, 1]) * 50).astype(int).T
        ok = (i >= 0) & (i < 210) & (j >= 0) & (j < 310) & (q[:, 1] < 0.93)
        np.minimum.at(grid, (j[ok], i[ok]), q[ok, 1])
        for _ in range(16):
            p = np.pad(grid, 1, mode="edge")
            grid = np.where(
                np.isfinite(grid),
                grid,
                np.minimum.reduce(
                    [p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]]
                ),
            )
        grid[~np.isfinite(grid)] = 0.65
        for _ in range(7):
            p = np.pad(grid, 1, mode="edge")
            grid = (
                grid * 2.0 + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
            ) / 6.0
        self.grid = grid
        self.parts = []

    def xyz(self, x, d, h):
        x, d, h = np.broadcast_arrays(x, d, h)
        a = np.clip((x + 2.1) * 50, 0, 208.99)
        b = np.clip((d + 1) * 50, 0, 308.99)
        j, i = b.astype(int), a.astype(int)
        f, g = a - i, b - j
        q = self.grid
        depth = (1 - g) * ((1 - f) * q[j, i] + f * q[j, i + 1]) + g * (
            (1 - f) * q[j + 1, i] + f * q[j + 1, i + 1]
        )
        return np.stack([x, depth - h, -d], -1)

    def add(self, p, f, mat):
        self.parts.append((np.reshape(p, (-1, 3)), triangles(np.array(f, int)), mat))

    def pipe(self, path, r, mat, *, segments=7):
        path = np.asarray(path)
        angle = np.arange(segments) * 2 * np.pi / segments
        form = r * np.c_[np.cos(angle), np.sin(angle)]
        v = sweep(path[None], np.array([[[0.0, -1.0, 0.0]]]), form)[0]
        idx = np.arange(len(v) * segments).reshape(-1, segments)
        a = idx[:-1].ravel()
        b = np.roll(idx[:-1], -1, axis=1).ravel()
        self.add(v, np.c_[a, a + segments, b + segments, b], mat)

    def seam(self, path, pitch=0.038):
        p, f = topstitch(
            path[None],
            np.array([[[0.0, -1.0, 0.0]]]),
            pitch=pitch,
            radius=0.00255,
            lift=0.0022,
        )
        self.add(p[0], f, "thread")

    def patch(
        self, chart, mat, *, bevel=0.009, puff=0.0, xres=23, zres=16, stitch=False
    ):
        # A rounded stair-free edge profile with an independent turned-in side.
        def axis(n):
            return np.r_[
                0.0, 0.018, 0.047, np.linspace(0.08, 0.92, n), 0.953, 0.982, 1.0
            ]

        u, v = np.meshgrid(axis(xres), axis(zres))
        x, d, h = chart(u, v)
        edge = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v))
        roll = bevel * (1.0 - np.minimum(1.0, edge / 0.066)) ** 2
        p = self.xyz(x, d, h + puff * np.sin(np.pi * u) * np.sin(np.pi * v) - roll)
        k = np.arange(u.size).reshape(u.shape)
        a = k[:-1, :-1].ravel()
        n = k.shape[1]
        f = np.c_[a, a + n, a + n + 1, a + 1]
        rim = np.r_[k[0, :-1], k[:-1, -1], k[-1, :0:-1], k[:0:-1, 0]]
        side = p.reshape(-1, 3)[rim].copy()
        side[:, 1] += max(0.015, bevel * 2.75)
        bottom = np.arange(len(rim)) + u.size
        walls = np.c_[rim, np.roll(rim, -1), np.roll(bottom, -1), bottom]
        self.add(np.vstack([p.reshape(-1, 3), side]), np.vstack([f, walls]), mat)
        if stitch:
            for line in (p[2, 2:-2], p[-3, 2:-2], p[2:-2, 2], p[2:-2, -3]):
                self.seam(line)
        return p

    def tab(self, x, d, w, height, h, mat, *, incline=0.0, clip=0.12, **kw):
        def chart(u, v):
            corner = np.maximum(0.0, 1.0 - np.minimum(v, 1.0 - v) / max(0.01, clip))
            span = w - np.minimum(w * 0.32, height * 2 * clip) * corner**1.5
            return x + (u - 0.5) * span + incline * (v - 0.5), d + height * (v - 0.5), h

        return self.patch(chart, mat, **kw)

    def studs(self, p, r, mat):
        center = np.asarray(p).reshape(-1, 3)
        a, b = np.meshgrid(np.arange(9) * 2 * np.pi / 9, np.linspace(-1.56, 1.56, 7))
        ball = np.stack([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)], -1)
        k = np.arange(a.size).reshape(a.shape)
        u, v = k[:-1].ravel(), np.roll(k, -1, axis=1)[:-1].ravel()
        f = np.c_[u, v, v + 9, u + 9]
        self.add(
            center[:, None, :] + r * ball.reshape(1, -1, 3),
            (f[None] + np.arange(len(center))[:, None, None] * a.size).reshape(-1, 4),
            mat,
        )

    def merge(self):
        if not self.parts:
            raise ValueError("Empty trim")
        coords, faces, materials = [], [], []
        num = 0
        for p, f, m in self.parts:
            faces.append(f + num)
            num += len(p)
            coords.append(p)
            materials.append(np.full(len(f), m, dtype="U16"))
        p = np.vstack(coords) * self.unit + self.origin
        if not np.isfinite(p).all():
            raise ValueError("Invalid chart")
        return p, np.vstack(faces), np.concatenate(materials)


def harness(bib, *, rows=4, accent=True):
    """Floating yoke with reinforced binding, strap locks and articulated webbing."""
    # Each shoulder feeds the edge of the bib. Perimeters seat under the tape.
    t = np.linspace(0, 1, 61)
    for sign in (-1, 1):

        def rail(v):
            return sign * (0.79 + 0.35 * v - 0.048 * np.sin(v * np.pi))

        def strap(u, v):
            return (
                rail(v) + (u - 0.5) * (0.49 + 0.14 * v),
                -0.48 + v * 1.99,
                0.064 + 0.014 * np.sin(v * np.pi),
            )

        bib.patch(strap, "rubber", bevel=0.017, puff=0.012, stitch=True, zres=55)

        def inset(u, v):
            x, d, h = strap(0.13 + 0.74 * u, v)
            return x, d, h + 0.031 + 0.0045 * np.sin(v * 221)

        bib.patch(inset, "tape", bevel=0.012, zres=118, stitch=True)
        for side in (-1, 1):
            x, d, h = strap(0.5 + 0.485 * side, t)
            bib.pipe(bib.xyz(x, d, h - 0.007), 0.012, "rim")
        # Closed belt keepers. Small curved wire, prongs and dark backing.
        for value in (0.135, 0.53):
            d = -0.48 + 1.99 * value
            x = rail(value)
            bib.tab(
                x, d, 0.524, 0.192, 0.131, "edge", incline=0.032 * sign, bevel=0.012
            )
            for j in (-1, 1):
                bib.pipe(
                    bib.xyz(
                        x + (t - 0.5) * 0.492 + j * 0.012 * sign, d + j * 0.071, 0.155
                    ),
                    0.018,
                    "steel",
                )
                bib.pipe(
                    bib.xyz(
                        x + j * 0.242 + 0.027 * sign * (t - 0.5),
                        d + (t - 0.5) * 0.144,
                        0.155,
                    ),
                    0.023,
                    "steel",
                )
            bib.tab(
                x,
                d,
                0.29,
                0.126,
                0.166,
                "tape",
                bevel=0.008,
                stitch=True,
                xres=12,
                zres=7,
            )
        if accent:
            bib.tab(
                rail(0.655),
                0.82,
                0.30,
                0.038,
                0.124,
                "signal",
                bevel=0.004,
                zres=3,
                clip=0.04,
            )
        for j in (0, 1, 2):
            d = 0.93 + 0.16 * j
            x = rail((d + 0.48) / 1.99)
            bib.tab(
                x,
                d,
                0.324,
                0.087,
                0.135,
                "edge",
                incline=0.014 * sign,
                bevel=0.007,
                xres=12,
                zres=5,
            )

        # Chest side reinforcement.
        def cheek(u, v):
            return (
                sign * (1.14 + 0.25 * v) + (0.34 + 0.16 * v) * (u - 0.5),
                0.86 + 1.74 * v,
                0.043,
            )

        bib.patch(cheek, "base", stitch=True, bevel=0.014, puff=0.015)
    # The throat binding follows the shallow scoop on the garment.
    a = t * 2 - 1
    d = 0.058 - 0.118 * a * a
    edge = bib.xyz(a * 0.604, d, 0.036)
    bib.pipe(edge, 0.024, "rim")
    bib.seam(bib.xyz(a * 0.598, d + 0.043, 0.041))

    def plate(u, v):
        s = 2 * u - 1
        w = (
            0.685
            + 0.426 * np.minimum(1.0, v * 2.25)
            - 0.165 * np.maximum(0.0, (v - 0.867) / 0.133)
        )
        return s * w, 0.183 + 1.34 * v - 0.095 * s * s, 0.059

    p = bib.patch(
        plate, "plate", xres=40, zres=35, bevel=0.022, puff=0.035, stitch=True
    )
    for line in (p[-1], p[0], p[:, 0], p[:, -1]):
        bib.pipe(line, 0.014, "edge")
    for sign in (-1.0, 1.0):
        # Herringbone reinforcements with trapped cord.
        for k in range(2):
            x = sign * (0.289 + 0.507 * t)
            d = 0.749 - 0.204 * t + 0.128 * k
            bib.pipe(bib.xyz(x, d, 0.097), 0.011, "rim")
            bib.seam(bib.xyz(x, d + 0.031, 0.096))
        bib.tab(
            sign * 0.724, 1.126, 0.496, 0.189, 0.107, "tape", bevel=0.011, stitch=True
        )
        bib.studs(bib.xyz(sign * np.array([0.55, 0.90]), 1.124, 0.127), 0.027, "steel")
    # Separate abdominal bands and lifted loops, tucked in at each bar tack.
    bib.tab(
        0,
        2.83,
        2.82,
        2.63,
        0.046,
        "base",
        clip=0.08,
        bevel=0.018,
        puff=0.02,
        stitch=True,
        xres=55,
        zres=50,
    )
    for i in range(rows):
        d = 1.817 + i * 0.514

        def row(u, v):
            lift = 0.039 * (0.5 - 0.5 * np.cos(2 * np.pi * 6 * u)) ** 0.58
            return (
                (u - 0.5) * 2.584,
                d + 0.251 * (v - 0.5) - 0.035 * (2 * u - 1) ** 2,
                0.101 + lift,
            )

        bib.patch(row, "tape", bevel=0.010, xres=100, zres=9, stitch=True)
        for j in range(7):
            x, z, h = row(j / 6.0, t)
            bib.pipe(bib.xyz(x, z, h + 0.0035), 0.005, "rim")
        if i == 0 and accent:
            bib.tab(
                0.61,
                d + 0.006,
                0.13,
                0.277,
                0.146,
                "signal",
                bevel=0.008,
                clip=0.04,
                xres=7,
                zres=9,
            )
            bib.tab(
                0.61,
                d + 0.006,
                0.084,
                0.175,
                0.166,
                "rubber",
                bevel=0.007,
                xres=6,
                zres=7,
            )
    return bib


def identification(bib, *, size=1.0):
    """Paired pressed-steel tags with separate rolled edges, holes and ball chain."""
    if not 0.5 <= size <= 1.5:
        raise ValueError("Invalid tag size")

    def chain(line):
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        points = np.linspace(0, s[-1], max(3, int(s[-1] / 0.031)))
        bib.pipe(line, 0.006, "steel", segments=5)
        bib.studs(
            np.column_stack([np.interp(points, s, x) for x in line.T]), 0.012, "silver"
        )

    t = np.linspace(0, 1, 97)
    for sign in [-1, 1]:
        x = 0.567 * sign * (1 - t) ** 1.1 - 0.055 * t
        d = -0.17 + 0.816 * t
        chain(bib.xyz(x, d, 0.072 + 0.06 * t + 0.019 * np.sin(t * np.pi)))

    def pendant(cx, drop, angle, h):
        cos, sin = np.cos(angle), np.sin(angle)

        def point(x, d, bias):
            return bib.xyz(
                cx + size * (x * cos - d * sin),
                drop + size * (x * sin + d * cos),
                h + bias + 0.009 * x,
            )

        def plate(u, v):
            d = (v - 0.5) * 0.442
            y = np.maximum(abs(d) - 0.142, 0.0)
            x = (2 * u - 1) * (0.056 + np.sqrt(np.maximum(0.0, 0.079**2 - y**2)))
            xyz = point(x, d, 0.0)
            return xyz[..., 0], -xyz[..., 2], h

        p = bib.patch(plate, "silver", bevel=0.006, xres=12, zres=25)
        border = np.concatenate([p[0], p[1:, -1], p[-1, -2::-1], p[-2::-1, 0]])
        bib.pipe(border, 0.012, "seal")
        c = point(
            0.029 * np.cos(t * 2 * np.pi), -0.158 + 0.029 * np.sin(t * 2 * np.pi), 0.011
        )
        bib.pipe(c, 0.006, "steel")
        bib.studs(point(0, -0.158, 0.004), 0.021, "rubber")
        # Interrupted swaged grooves. Keep the field free of lettering.
        for i in range(4):
            w = (0.168, 0.128, 0.154, 0.094)[i]
            bib.pipe(
                point((t - 0.5) * w - 0.010, 0.125 - i * 0.043, 0.002),
                0.0046,
                "steel",
                segments=5,
            )
        return point(0, -0.158, 0.016)

    pin = pendant(0.072, 1.187, -0.135, 0.158)
    lower = pendant(-0.088, 0.792, 0.243, 0.193)
    branch = lower * (1 - t[:, None]) + pin * t[:, None]
    branch[:, 0] += 0.145 * np.sin(t * np.pi)
    branch[:, 1] -= 0.054 * np.sin(t * np.pi)
    chain(branch)
    return bib


def cloth_materials():
    """Distinct woven, bonded, rubber, oxide and brushed metal responses."""
    import bpy
    from .look_response import node, scale

    data = {}

    def weave(label, color, rough, m=0.0, fuzz=0.0, grain=0.00013, band=False):
        mat = bpy.data.materials.new("Wardrobe • " + label)
        mat.use_nodes = True
        nt = mat.node_tree
        link = nt.links.new
        p = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        p.inputs["Metallic"].default_value = m
        p.inputs["Sheen Weight"].default_value = fuzz
        p.inputs["Sheen Roughness"].default_value = 0.46
        p.inputs["Specular IOR Level"].default_value = 0.334 if m == 0 else 0.5
        uv = node(nt, "TexCoord").outputs["Object"]
        # Object-space texture holds the size of the weave across islands.
        broad = node(
            nt, "TexNoise", Vector=uv, Scale=5.2, Detail=4.0, Roughness=0.78
        ).outputs[0]
        fine = node(nt, "TexNoise", Vector=uv, Scale=126.0, Detail=2.4).outputs[0]
        if band:
            wave = node(nt, "TexWave")
            wave.bands_direction = "X"
            link(uv, wave.inputs["Vector"])
            wave.inputs["Scale"].default_value = 36.0
            wave.inputs["Distortion"].default_value = 0.74
            mix = node(nt, "MixRGB")
            mix.inputs[0].default_value = 0.45
            link(wave.outputs["Fac"], mix.inputs[1])
            link(fine, mix.inputs[2])
            fine = mix.outputs[0]
        var = node(nt, "MixRGB")
        var.inputs[0].default_value = 0.48
        link(broad, var.inputs[1])
        link(fine, var.inputs[2])
        pigment = node(nt, "MixRGB")
        pigment.inputs[1].default_value = (*[v * 0.51 for v in color], 1.0)
        pigment.inputs[2].default_value = (*[v * 1.47 for v in color], 1.0)
        link(var.outputs[0], pigment.inputs[0])
        link(pigment.outputs[0], p.inputs["Base Color"])
        link(scale(nt, var.outputs[0], 0.28, rough - 0.14), p.inputs["Roughness"])
        bump = node(nt, "Bump", Height=fine, Strength=0.42, Distance=grain)
        link(bump.outputs[0], p.inputs["Normal"])
        data[label] = mat

    weave("base", (0.014, 0.017, 0.022), 0.64, fuzz=0.19, grain=0.00017)
    weave("rubber", (0.006, 0.008, 0.010), 0.48, grain=0.00011)
    weave("rim", (0.018, 0.020, 0.024), 0.41, 0.11)
    weave("tape", (0.023, 0.027, 0.031), 0.52, fuzz=0.125, band=True)
    weave("plate", (0.020, 0.022, 0.025), 0.44, 0.115, grain=0.00016)
    weave("edge", (0.009, 0.011, 0.013), 0.37, 0.165)
    weave("thread", (0.071, 0.066, 0.055), 0.58, fuzz=0.1)
    weave("signal", (0.236, 0.016, 0.007), 0.45, fuzz=0.054)
    weave("steel", (0.094, 0.102, 0.115), 0.36, 0.85, grain=0.000043)
    weave("silver", (0.36, 0.351, 0.328), 0.325, 0.91, grain=0.000032)
    weave("seal", (0.026, 0.025, 0.024), 0.32, 0.4, grain=0.000065)
    return data


def bind_chart(garment, name, parts, library):
    """Bind the detail chart to an evaluated animated support by front ray hits."""
    import bpy
    from mathutils.bvhtree import BVHTree
    from .dressed_detail import array
    from .pile_binding import attach_triangles

    dg = bpy.context.evaluated_depsgraph_get()
    mesh = garment.evaluated_get(dg).data
    mesh.calc_loop_triangles()
    pts = array(mesh.vertices, "co")
    tri = array(mesh.loop_triangles, "vertices", 3, "i")
    tri = tri[np.min(pts[tri, 1], axis=1) < np.median(pts[:, 1]) + 0.28 * parts.unit]
    corners, faces, col = parts.merge()
    bvh = BVHTree.FromPolygons(pts.tolist(), tri.tolist(), all_triangles=True)
    y = pts[:, 1].min() - parts.unit
    found = np.empty_like(corners)
    index = np.empty(len(corners), int)
    for i, p in enumerate(corners):
        v, _, j, _ = bvh.ray_cast((p[0], y, p[2]), (0, 1, 0))
        if j is None:
            v, _, j, _ = bvh.find_nearest(p)
        index[i] = j
        found[i] = v
    if np.max(np.linalg.norm(found - corners, axis=1)) > 0.5 * parts.unit:
        raise ValueError("Trim missed the front of the garment")
    ids = tri[index]
    a, b, c = pts[ids].astype(float).transpose(1, 0, 2)

    def dot(u, v):
        return (u * v).sum(1)

    u, v, w = b - a, c - a, found - a
    n = np.cross(u, v)
    den = np.maximum(dot(n, n), 1.0e-25)
    t = dot(n, np.cross(w, v)) / den
    s = dot(n, np.cross(u, w)) / den
    bary = np.clip(np.column_stack([1.0 - t - s, t, s]), 0, 1)
    bary /= np.maximum(bary.sum(1, keepdims=True), 1.0e-9)
    offsets = corners - (pts[ids] * bary[:, :, None]).sum(1)
    me = bpy.data.meshes.new(name)
    me.from_pydata(corners.tolist(), [], faces.tolist())
    me.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    choices, slot = np.unique(col, return_inverse=True)
    for key in choices:
        me.materials.append(library[key])
    me.polygons.foreach_set("material_index", np.ascontiguousarray(slot, "i"))
    for j in range(3):
        me.attributes.new("index" + str(j), "INT", "POINT").data.foreach_set(
            "value", np.ascontiguousarray(ids[:, j], "i")
        )
    for key, values in (("bary", bary), ("offsets", offsets)):
        me.attributes.new(key, "FLOAT_VECTOR", "POINT").data.foreach_set(
            "vector", np.ascontiguousarray(values, "f").ravel()
        )
    me.update()
    detail = bpy.data.objects.new(name, me)
    garment.users_collection[0].objects.link(detail)
    detail.parent = garment
    attach_triangles(detail, garment, tangent_frame=False)
    return detail


def finish(garment, *, rows=4, accent=True, tags=True):
    import bpy
    from .dressed_detail import array

    for m in garment.modifiers:
        if m.type == "SUBSURF" and m.show_render and m.levels != m.render_levels:
            m.levels = m.render_levels
    g = garment.evaluated_get(bpy.context.evaluated_depsgraph_get())
    bib = Bib(array(g.data.vertices, "co"))
    harness(bib, rows=rows, accent=accent)
    if tags:
        identification(bib)
    lib = cloth_materials()
    detail = bind_chart(garment, "Cutwork • webbing and hardware", bib, lib)
    for i in range(len(garment.data.materials)):
        garment.data.materials[i] = lib["base"]
    return detail
