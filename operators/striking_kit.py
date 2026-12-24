"""Section-fitted wraps, eye dressing, open vest, and combed pile in FK rest space."""

from types import SimpleNamespace
import numpy as np
from numpy import sin, cos, pi
import bpy as b
from mathutils.bvhtree import BVHTree
from . import (
    sport_cut,
    freeform as ff,
    mh_identity as identity,
    mh_surface,
    surface_fibers,
)
from .fitted_streetwear import gate
from .sleeved_cut import unit
from .pattern_cut import section


def contour(body, rig, assets, library, targets, skin_tint):
    """Transfer native facial targets onto fitted HM08 without changing pivots."""
    m = body.data
    k = m.shape_keys.key_blocks
    for channel, value in targets.items():
        if channel in k:
            k[channel].slider_max = max(1.0, value)
            k[channel].value = value
    fit = dict(np.load(library / "registered.npz"))
    src = fit["source"].copy()
    for name, weight in targets.items():
        if name in k:
            continue
        files = list((assets / "morphs").glob(name + ".target"))
        if not files:
            raise ValueError(name)
        for fn in files:
            q = np.loadtxt(fn)
            src[q[:, 0].astype(int)] += q[:, 1:] * weight
    fit["source"] = src
    p = fit["base"]
    source = src[: len(p), [0, 2, 1]] * [0.1, -0.1, 0.1] + fit["shift"]
    for name, shape in [
        ("Cranial registration", source),
        ("Core volume", p + 1.12 * fit["torso"]),
    ]:
        key = body.shape_key_add(name=name, from_mix=False)
        key.data.foreach_set("co", shape.astype("f").ravel())
        key.value = 1
    mh_surface.transfer(m, *mh_surface.uvdata(assets / "base.obj", "body"))
    identity._skin(m, library / "portrait-skin.png", skin_tint)
    identity._eyes(rig, assets, fit)
    b.context.view_layer.update()
    tree = BVHTree.FromObject(body, b.context.evaluated_depsgraph_get())
    brow = sport_cut.material("Burnt umber", (0.026, 0.009, 0.004), 0.8)
    brows = fit["brows"].copy()
    brows[:, 1] += 2.4
    for side in "LR":
        identity._arc(
            tree,
            fit["center"],
            brows,
            rig,
            side,
            brow,
            brow,
            density=125,
            thickness=1.45,
        )
    b.context.view_layer.update()


def textile_surface(name, c0, c1, scale=160, bump=0.0007):
    mat = sport_cut.material(name, c0, 0.59)
    tree = mat.node_tree
    link = tree.links.new
    bs = tree.nodes.get("Principled BSDF")
    bs.inputs["Sheen Weight"].default_value = 0.14
    tex = tree.nodes.new("ShaderNodeTexNoise")
    tex.inputs["Scale"].default_value = scale
    tex.inputs["Detail"].default_value = 4.7
    tex.inputs["Roughness"].default_value = 0.7
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.24
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[0].color = (*c0, 1)
    ramp.color_ramp.elements[1].color = (*c1, 1)
    link(tex.outputs[0], ramp.inputs[0])
    link(ramp.outputs[0], bs.inputs["Base Color"])
    fine = tree.nodes.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = scale * 4.0
    fine.inputs["Detail"].default_value = 2.8
    grain = tree.nodes.new("ShaderNodeBump")
    grain.inputs["Distance"].default_value = bump
    grain.inputs["Strength"].default_value = 0.42
    link(fine.outputs[0], grain.inputs["Height"])
    link(grain.outputs[0], bs.inputs["Normal"])
    return mat


class WrapFit(sport_cut.Fit):
    def face_band(self, fabric, side="R"):
        sign = 1 if side == "L" else -1
        center = self.joint("eye." + side)
        radius = abs(center[0])

        def forehead(x, z, depth):
            start = self.skin[:, 1].min() - 0.1
            q = self.tree.ray_cast((x, start, z), (0, 1, 0))[0]
            if q is None:
                raise ValueError("Dressing outside head")
            return np.array(q) + [0, -depth, 0]

        # Convex oval over the orbit with a raised piped perimeter.
        a = np.linspace(0, 2 * pi, 55)[None]
        u = np.linspace(0.005, 1, 15)[:, None]
        x = center[0] + radius * 0.952 * u * cos(a)
        z = center[2] + radius * 0.76 * u * sin(a) + 0.21 * sign * (x - center[0])
        g = np.array(
            [
                [forehead(xx, zz, 0.0025) for xx, zz in zip(x1, z1)]
                for x1, z1 in zip(x, z)
            ]
        )
        depth = np.linalg.lstsq(
            np.c_[g[-1, :, 0], g[-1, :, 2], np.ones(len(g[-1]))],
            g[-1, :, 1],
            rcond=None,
        )[0]
        outer = g[-1, :, 1]
        # Exclude the orbital opening itself from the fit. Only sample the
        # outline, then drape the interior over a convex leather eye cup.
        plane = depth[0] * x + depth[1] * z + depth[2]
        g[..., 1] = plane - 0.014 * (1 - u * u) + u**4 * (outer - plane[-1])
        g[..., 1] -= 0.006 * (1 - u**3)
        g[..., 1] -= 0.0036
        self.panels("Orbit | leather", [(g, True, None)], fabric, 0.003)
        self.cordage("Orbit | piping", [(g[-1], 0.00175)], fabric)
        # Ascending band measured against a full radial scan at each height.
        az = np.linspace(0, 2 * pi, 128)
        phase = 0.32 * sign
        yy = np.mean(section(self.skin, center[2] + radius, 0.008)[:, 1])
        w = np.linspace(-0.006, 0.006, 6)
        band = []
        for rise in w:
            loop = []
            for angle in az:
                phi = phase + angle
                q = (
                    center[2]
                    + rise
                    + radius
                    * (0.57 + 0.5 * (1 - cos(angle)) + 0.62 * np.sin(angle) ** 2)
                )
                r = np.array([sin(phi), -cos(phi), 0])
                hit = self.tree.ray_cast(np.array([0, yy, q]) + r * 0.3, -r)[0]
                loop.append(np.asarray(hit) + r * 0.003)
            band.append(loop)
        self.panels("Orbit | strap", [(np.asarray(band), True, None)], fabric, 0.002)

    def diagonal(self, a, c, width, mat):
        """Registered scar, projected against front-facing thorax."""
        t, u = np.meshgrid(np.linspace(0, 1, 120), np.linspace(-1, 1, 9), indexing="ij")
        p = a[None, None] + (c - a)[None, None] * t[..., None]
        x = p[..., 0] + width * (
            0.24 * sin(t * 15) + 0.13 * sin(47 * t) + u * sin(pi * t) ** 0.4
        )
        z = p[..., 2] + 0.3 * width * u
        rows = []
        for xx, zz, uu in zip(x, z, u):
            row = []
            for i, j, k in zip(xx, zz, uu):
                hit = self.tree.ray_cast((i, -0.5, j), (0, 1, 0))[0]
                if hit is None:
                    return
                row.append(np.asarray(hit) + [0, -0.00046 - 0.0015 * (1 - k * k), 0])
            rows.append(row)
        self.panels(
            "Sternum | old scar", [(np.asarray(rows), False, None)], mat, 0.00038
        )

    def wraps(self, linen, braid):
        """Measure concentric rings around each forearm, shin and upper arm."""
        panels = []
        lines = []
        cord = []
        for side in "LR":
            for joint, end, start, stop, radius in [
                ("lowerleg01", "foot", 0.19, 1.045, 0.064),
                ("upperarm01", "lowerarm01", 0.54, 0.63, 0.068),
            ]:
                A = self.joint(joint + "." + side)
                B = self.joint(end + "." + side)
                d = unit(B - A)
                U = unit(np.cross(d, [0, 1, 0]))
                V = np.cross(d, U)
                t = np.linspace(start, stop, 65 if joint != "upperarm01" else 9)
                a = np.linspace(0, 2 * pi, 49)
                cir = cos(a[:, None]) * U + sin(a[:, None]) * V
                rings = []
                centers = A + (B - A) * t[:, None]
                for k, o in enumerate(centers):
                    dst = []
                    for r in cir:
                        hit = self.tree.ray_cast(
                            o + radius * 1.65 * r, -r, radius * 1.68
                        )[0]
                        dist = (
                            np.linalg.norm(np.asarray(hit) - o) if hit else radius * 0.6
                        )
                        dst.append(np.clip(dist, radius * 0.45, radius * 1.4))
                    rings.append(dst)
                r = np.array(rings)[:, :-1]
                for k in range(5):
                    r = 0.45 * r + 0.275 * (np.roll(r, -1, 1) + np.roll(r, 1, 1))
                    r[1:-1] = 0.42 * r[1:-1] + 0.29 * (r[:-2] + r[2:])
                r = np.c_[r, r[:, 0]] + 0.005
                if joint == "upperarm01":
                    for k in [1, 4, 7]:
                        for turn in (0, pi):
                            path = (
                                centers[k]
                                + (r[k, :, None] + 0.0024 * cos(a[:, None] * 20 + turn))
                                * cir
                            )
                            path += 0.0024 * sin(a[:, None] * 20 + turn) * d
                            cord.append((path, 0.0031))
                    continue
                phase = (
                    np.linspace(0, 11 * 2 * pi, len(r))[:, None]
                    + a[None]
                    + 0.50 * sin(2 * a[None] + t[:, None] * 8)
                )
                r += 0.0014 * cos(phase) + 0.0008 * sin(4 * a[None] + 17 * t[:, None])
                grid = centers[:, None] + r[..., None] * cir
                grid = self.protect(grid, 0.0035)
                panels.append((grid, True, None))
                for j in range(1, len(grid) - 1, 5):
                    lines.append((grid[j] + 0.0007 * cir, 0.00085))
        self.panels("Bindings | wraps", panels, linen, 0.0026)
        self.cordage("Bindings | edges", lines, linen)
        self.cordage("Bindings | arm ropes", cord, braid)
        self.gauze(linen)

    def gauze(self, mat):
        """Use actual posed muscle loops for tight bandaging across the wrists."""
        ob = self.body.copy()
        ob.data = self.body.data.copy()
        ob.name = "Bindings | forearms"
        self.collection.objects.link(ob)
        ob.data.materials.clear()
        ob.data.materials.append(mat)
        for p in ob.data.polygons:
            p.material_index = 0
        p = np.asarray([v.co[:] for v in self.body.data.vertices])
        mask = ob.vertex_groups.new(name="Elbow to palm")
        phase = np.zeros(len(p))
        for s, side in zip((1, -1), "LR"):
            start = self.joint("lowerarm01." + side)
            stop = self.joint("wrist." + side)
            d = unit(stop - start)
            arc = (p - start) @ d
            axis = p - start - arc[:, None] * d
            radial = np.linalg.norm(axis, axis=1)
            u = unit(np.cross(d, [0, 1, 0]))
            v = np.cross(d, u)
            angle = np.arctan2(axis @ v, axis @ u)
            phi = arc * 2 * pi / 0.018 + angle + 0.5 * sin(arc * 58 + angle * 2)
            selection = (p[:, 0] * s > 0.215) & (radial < 0.155)
            phase[selection] = phi[selection]
            zone = np.minimum(arc - 0.025, np.linalg.norm(stop - start) + 0.083 - arc)
            w = np.clip(0.5 + zone / 0.026, 0.0, 1.0)
            for i in np.flatnonzero(selection & (w > 0)):
                mask.add([int(i)], float(w[i]), "REPLACE")
        sub = next(m for m in ob.modifiers if m.type == "SUBSURF")
        sub.levels = 2
        sub.render_levels = 2
        bodykey = ob.shape_key_add(name="Bias ridges", from_mix=False)
        xyz = np.array([v.co[:] for v in bodykey.data])
        normal = unit(np.array([v.normal[:] for v in self.body.data.vertices]))
        xyz += normal * (0.003 + 0.0012 * cos(phase))[:, None]
        bodykey.data.foreach_set("co", xyz.astype("f").ravel())
        bodykey.value = 1
        cut = ob.modifiers.new("Forearm ends", "MASK")
        cut.vertex_group = mask.name
        cut.threshold = 0.5
        cut.use_smooth = True
        gauge = ob.modifiers.new("Rolled muslin", "SOLIDIFY")
        gauge.thickness = 0.0048
        gauge.offset = 1
        edge = ob.modifiers.new("Soft cut", "BEVEL")
        edge.width = 0.00074
        edge.segments = 2

    def shell(self, canvas, rim):
        """Back vest and bias-cut side panels open from clavicle to waist."""
        neck = self.joint("neck01")[2]
        upper = neck - 0.070
        low = self.h - 0.021
        outer = self.shoulder
        z = np.linspace(low, upper, 62)
        arc = np.linspace(0, 1, 93)
        rows = []
        for k, h in enumerate(z):
            lo, hi = section(self.skin, h, 0.009, xlim=(-outer, outer))
            w, d = (hi - lo) * 0.5 + np.array([0.017, 0.016])
            mid = (hi[1] + lo[1]) * 0.5
            angle = 1.02 - 0.24 * gate((h - low) / 0.25)
            a = angle + arc * (2 * pi - 2 * angle)
            fold = 0.004 * sin(a * 8 + (0.65 + sin(a * 4)) * h * 16) + 0.002 * sin(
                a * 15 + h * 8
            )
            fold += (
                0.004 * sin(h * 86 + sin(2 * a) * 4) * gate((self.h + 0.14 - h) / 0.14)
            )
            rows.append(
                np.stack(
                    [(w + fold) * sin(a), mid - (d + fold) * cos(a), h + 0 * a], -1
                )
            )
        grid = self.protect(np.asarray(rows), 0.009)
        for _ in range(10):
            grid[1:-1] = 0.5 * grid[1:-1] + 0.25 * (grid[:-2] + grid[2:])
            grid[:, 1:-1] = 0.55 * grid[:, 1:-1] + 0.225 * (grid[:, :-2] + grid[:, 2:])
        # Tension in the body of the back, subdued under the fur trim.
        t = np.linspace(0, 1, len(grid))[:, None]
        a = np.linspace(-1, 1, grid.shape[1])[None]
        amp = 0.0032 * sin(a * 23 + 1.8 * sin(9 * t)) + 0.0022 * sin(41 * t + 4 * a)
        grid[..., 1] += amp * gate((0.6 - abs(a)) / 0.3)
        center = grid.shape[1] // 2
        self.cordage(
            "Gilet | rear topstitch",
            [
                (grid[:, j] + [0, 0.0019, 0], 0.0015)
                for j in [center, center - 1, center + 1]
            ],
            canvas,
        )
        for s in (-1, 1):
            t = np.linspace(0.0, 1.0, 57)
            ts = ff.sample_sheet(
                grid, np.c_[0.065 + 0.871 * t, 0.5 + s * (0.034 + 0.226 * t)]
            )
            self.cordage(
                "Gilet | back shaping seam", [(ts + [0, 0.0025, 0], 0.0046)], canvas
            )
            self.cordage(
                "Gilet | back seam piping", [(ts + [0, 0.0067, 0], 0.00085)], rim
            )
        self.panels("Gilet | open back", [(grid, True, None)], canvas, 0.004)
        self.cordage(
            "Gilet | bound edges", [(grid[:, 0], 0.004), (grid[:, -1], 0.004)], rim
        )
        return grid

    def sash(self, waist, mat):
        a = np.linspace(-pi, pi, 133)[None]
        h = np.linspace(0, 1, 23)[:, None]
        r = (
            0.025
            + 0.004 * sin(5 * a + 17 * h)
            + 0.002 * sin(4 * a - 29 * h)
            + 0.008 * cos(a + h * 14)
        )
        p = np.stack(
            [
                (waist["waist_rx"] + r) * sin(a),
                waist["waist_y"] - (waist["waist_ry"] + r) * cos(a),
                waist["waist_z"] + 0.052 * h - 0.038 + 0.011 * sin(a * 2 + 3 * h),
            ],
            -1,
        )
        self.panels("Sash | gathered", [(p, True, None)], mat, 0.005)
        ribbons = []
        anchor = p[len(p) // 2, len(p[0]) // 2]
        for s in [-1, 1]:
            u, v = np.meshgrid(
                np.linspace(0, 1, 43), np.linspace(-1, 1, 12), indexing="ij"
            )
            drape = np.stack(
                [
                    s * u * 0.048 + v * 0.038 * (0.71 + 0.40 * u),
                    -0.034 * u + 0.009 * sin(7 * v + 5 * u) - 0.022 * sin(u * pi),
                    -u * (0.242 + 0.055 * s) + 0.012 * v * (u**3),
                ],
                -1,
            )
            ribbons.append((anchor + drape, True, None))
        self.panels("Sash | tails", ribbons, mat, 0.004)

    def ruff(self, shade, lights, *, density=10800, seed=75):
        """A tapered fur collar combed towards the ends. Preserve strand-root weights."""

        sh = self.shoulder
        neck = self.joint("neck01")
        a = np.linspace(-2.52, 2.52, 104)
        ends = gate((abs(a) - 1.18) / 1.44)
        center = np.stack(
            [
                sh * 0.99 * sin(a),
                neck[1] + sh * 0.75 * cos(a) - 0.036 * ends,
                neck[2] - 0.011 - 0.165 * ends,
            ],
            -1,
        )
        midaxis = unit(np.gradient(center, axis=0))
        out = unit(np.stack([sin(a), cos(a), 0 * a], -1))
        v = unit(np.cross(out, midaxis))
        out = unit(np.cross(midaxis, v))
        q = np.linspace(0, 2 * pi, 23)
        taper = 0.05 + 0.95 * gate((2.526 - abs(a)) / 0.375)
        ru = (0.045 + 0.023 * (1 - ends) + 0.003 * sin(a * 8)) * taper
        rv = (0.046 + 0.016 * (1 - ends) + 0.004 * cos(a * 9)) * taper
        ring = (
            center[:, None]
            + (ru[:, None] * cos(q))[..., None] * out[:, None]
            + (rv[:, None] * sin(q))[..., None] * v[:, None]
        )
        p = self.protect(ring, 0.008)
        self.panels("Mantle | lining", [(p, True, None)], shade, 0.005)
        coords, quads, _ = ff.sheet(p)
        faces = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
        i = faces[:, 0] // len(q)
        fdir = np.cross(
            coords[faces[:, 1]] - coords[faces[:, 0]],
            coords[faces[:, 2]] - coords[faces[:, 0]],
        )
        inv = ((coords[faces[:, 0]] - center[i]) * fdir).sum(1) < 0
        faces[inv] = faces[inv, ::-1]
        field = SimpleNamespace(p=coords, f=faces)

        def flow(x, n):
            facing = x - neck
            comb = np.stack(
                [1.3 * facing[:, 0], facing[:, 1] + 0.12, -0.32 * np.ones(len(n))], 1
            )
            return (
                0.12 + 0.88 * gate((n[:, 2] + 0.72) * 0.96),
                0.041 + 0.012 * sin(x[:, 0] * 33),
                comb,
            )

        paths, rad = surface_fibers.grow(
            field, flow, density, seed=seed, samples=5, radius=0.00112
        )
        rng = np.random.default_rng(seed)
        x, y, z = paths[:, 0, :].T
        phase = (x * 0.79 + z + y * 0.27) * 81 + 1.25 * sin(36 * y) + 0.9 * sin(z * 48)
        value = 0.5 + 0.49 * sin(phase) + rng.normal(0, 0.105, len(x))

        group = np.where(
            value < 0.21, 0, np.where(value < 0.48, 1, np.where(value < 0.8, 2, 3))
        )
        t = unit(paths[:, 1] - paths[:, 0])
        side = unit(np.cross(t, rng.normal(size=t.shape)))
        offset = side[:, None] * rad[:, :, None]
        vertices = np.stack((paths - offset, paths + offset), axis=2)
        ids = np.arange(len(vertices) * 10).reshape(-1, 5, 2)
        quads = np.stack(
            [ids[:, :-1, 0], ids[:, 1:, 0], ids[:, 1:, 1], ids[:, :-1, 1]], -1
        ).reshape(-1, 4)
        fur = self.mesh("Mantle | tiger guard hair", vertices, quads, shade)
        for m in lights:
            fur.data.materials.append(m)
        fur.data.polygons.foreach_set("material_index", np.repeat(group, 4).astype("i"))
