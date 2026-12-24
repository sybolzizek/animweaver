"""Last fitting, creased uppers and surface-sampled trim on a rigged low-top.
Local axes are +Z up, -Y forward, dimensional parameters are in bind metres.
"""

import numpy as np
from math import pi, tau
from . import freeform as ff, rigify_fit
from .bound_trim import Batch


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def outline(
    foot, ankle, *, toe_allowance=0.017, heel_allowance=0.009, clearance=0.009, n=120
):
    """Envelope of the loaded foot, widths reduced across the arch only."""
    p = foot[foot[:, 2] < ankle[2] + 0.002]
    if len(p) < 32:
        raise ValueError("Insufficient plantar samples")
    floor = p[:, 2].min()
    first = p[:, 1].min() - toe_allowance
    length = np.ptp(p[:, 1]) + heel_allowance + toe_allowance
    t = (p[:, 1] - first) / length
    fore = p[t < 0.46, 0]
    heel = p[t > 0.66, 0]
    heel_radius = np.ptp(heel) * 0.5 + clearance
    fore_radius = np.ptp(fore) * 0.5 + clearance
    fore_center = np.mean([fore.min(), fore.max()])
    heel_center = np.mean([heel.min(), heel.max()])
    a = np.arange(n) * tau / n
    y = (1 - np.cos(a)) * 0.5
    f = smooth((y - 0.29) / 0.56)
    x = fore_center * (1 - f) + heel_center * f
    w = fore_radius * (1 - f) + heel_radius * f
    w *= np.sqrt(np.maximum(0, 1 - np.abs(2 * y - 1) ** 4))
    return (
        np.c_[x + w * np.sign(np.sin(a)), first + length * y, np.full(n, floor)],
        first,
        length,
        fore_radius,
    )


def loafer(foot, ankle, *, sole=0.027, n=120):
    """Loft a closed toe box into a hollow ankle collar. Returns separate sole and upper."""
    edge, start, L, R = outline(foot, ankle, n=n)
    h = edge[0, 2]
    y = (edge[:, 1] - start) / L
    a = np.arange(n) * tau / n
    roll = 0.011 * (1 - smooth(y / 0.21)) + 0.003 * smooth((y - 0.92) / 0.08)
    mid = edge.mean(0)

    def band(width, z):
        p = edge.copy()
        p[:, :2] += (p[:, :2] - mid[:2]) * np.array([width / R, width / (L / 2)])
        p[:, 2] += z + roll
        return p

    bands = np.stack(
        [
            band(-0.004, -sole),
            band(0.0002, -sole),
            band(0.002, -sole + 0.003),
            band(0.002, -sole + 0.007),
            band(0.0028, -sole * 0.35),
            band(0.0034, -0.0002),
            band(0.0032, 0.002),
            band(0.001, 0.0035),
            band(-0.003, 0.0035),
        ]
    )
    shank = foot[(foot[:, 2] > ankle[2] - 0.009) & (foot[:, 2] < ankle[2] + 0.024)]
    center = 0.5 * (shank.min(0) + shank.max(0))
    rx, ry = np.ptp(shank, axis=0)[:2] * 0.5 + 0.003
    ry = min(ry, 0.164 * L)
    rim = np.column_stack(
        (
            center[0] + (rx + 0.004) * np.sin(a),
            center[1] - (ry + 0.002) * np.cos(a),
            ankle[2]
            + 0.003
            + 0.03 * np.maximum(np.cos(a), 0) ** 3
            + 0.009 * np.maximum(-np.cos(a), 0) ** 4,
        )
    )
    base = band(0.0004, 0.001)
    layers = []
    for t in np.linspace(0, 1, 39):
        blend = t**2.72
        p = base * (1 - blend) + rim * blend
        yy = (p[:, 1] - start) / L
        top = (
            h
            + ff.profile(
                (
                    (0, 0.035),
                    (0.15, 0.045),
                    (0.31, 0.055),
                    (0.48, 0.079),
                    (0.60, 0.106),
                    (0.70, 0.113),
                    (1, 0.082),
                ),
                yy,
            ).ravel()
        )
        fraction = smooth((t - 0.065) / 0.68)
        p[:, 2] = base[:, 2] + (top - base[:, 2]) * np.sin(t * pi * 0.5) ** 0.87
        p[:, 2] += (rim[:, 2] - top) * smooth((t - 0.66) / 0.34)
        p[:, 0] += 0.0013 * np.sin(pi * t) * np.sin(a)
        # Small tension creases at the flex point.
        p[:, 2] += (
            0.00165
            * np.sin(yy * 106 + 10 * a)
            * np.exp(-(((yy - 0.32) / 0.085) ** 2))
            * fraction
        )
        layers.append(p)
    return bands, np.stack(layers), start, L, R


def lowtops(body, rig, palette, *, sole=0.027, eyelets=6, applique=True):
    import bpy
    from mathutils.bvhtree import BVHTree

    body_eval = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    pts = np.array([v.co[:] for v in body_eval.data.vertices])
    leather, patch, lace, thread, light, foam, ink, metal = palette
    out = []
    for side, sign in [("L", 1), ("R", -1)]:
        suffix = "." + side
        ankle = np.array(rig.data.bones["foot" + suffix].head_local)
        toe = np.array(rig.data.bones["toe1-1" + suffix].head_local)
        toe[0] = ankle[0]
        foot = pts[(pts[:, 0] * sign > 0) & (pts[:, 2] < ankle[2] + 0.046)]
        bands, upper, y0, L, R = loafer(foot, ankle, sole=sole)

        def weights(x):
            w = rigify_fit.footwear_weights(
                x, ankle, toe, band=(-0.011, 0.06), toe_width=0.036
            )
            return dict(
                zip(("lowerleg02" + suffix, "foot" + suffix, "toe1-1" + suffix), w.T)
            )

        base = Batch()
        base.add(foam, ff.loft(bands, cap=True))
        base.add(ink, ff.loft(bands[:3] - np.array([0, 0, 0.0016]), cap=True))
        for i, m, r in [
            (3, thread, 0.00068),
            (5, light, 0.00135),
            (8, thread, 0.00115),
        ]:
            p = bands[i]
            base.cord(m, np.vstack([p, p[0]]), r)
        out.append(base.object("Footbed | " + side, rig, weights, sub=1))
        vamp = Batch()
        geom = ff.loft(upper)
        surface = BVHTree.FromPolygons(*geom)
        vamp.add(leather, geom)
        # Rolled binding and a dark lining over the hollow collar.
        rim = upper[-1]
        rim2 = rim.copy()
        rim2[:, :2] = rim2[:, :2] * 0.80 + 0.2 * rim2[:, :2].mean(0)
        vamp.add(ink, ff.loft([rim, rim2, rim2 - [0, 0, 0.03]]))
        vamp.cord(patch, np.vstack((rim, rim[0])), 0.004, segments=12)
        vamp.cord(light, np.vstack((rim, rim[0])) + [0, 0, 0.0026], 0.0015)
        for u in (0.20, 0.89):
            q = upper[:35]
            c = (q[:, :, 1] - y0) / L
            # Trace across actual sections of the closed upper for panel stitching.
            half = c.shape[1] // 2
            for k in (-1, 1):
                lines = []
                for row, station in zip(q, c):
                    if u < station[0] or u > station[half]:
                        break
                    j = max(1, min(half, int(np.searchsorted(station[: half + 1], u))))
                    t = (u - station[j - 1]) / max(1e-9, station[j] - station[j - 1])
                    lines.append(row[k * (j - 1)] * (1 - t) + row[k * j] * t)
                if len(lines) < 3:
                    continue
                p = np.array(lines)
                p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-5]]
                if len(p) > 2:
                    trimline = ff.path(p, 50)
                    vamp.cord(patch, trimline, 0.00145)
                    for i in range(1, 47, 4):
                        vamp.cord(
                            thread,
                            trimline[i : i + 3] + [k * 0.00086, 0.00165, 0.00035],
                            0.00038,
                            segments=6,
                        )
        out.append(vamp.object("Upper | " + side, rig, weights, sub=1))
        trim = Batch()

        def hit(x, y, z, fallback, axis):
            p = surface.ray_cast((x, y, z), axis)[0]
            return np.array(p) if p is not None else np.array(fallback)

        def dorsal(offset, u):
            x = ankle[0] + offset
            y = y0 + u * L
            return hit(x, y, 0.25, [x, y, ankle[2] + 0.034], (0, 0, -1))

        def tongue(x, t):
            p = dorsal(x, 0.279 + 0.344 * t)
            p[2] += 0.003 + (0.017 + 0.006 * (1 - (x / 0.031) ** 2)) * smooth(
                (t - 0.75) / 0.25
            )
            return p

        tg = np.array(
            [
                [tongue(x, t) for t in np.linspace(0, 1, 45)]
                for x in np.linspace(-0.031, 0.031, 23)
            ]
        )
        trim.add(patch, ff.sheet(tg))
        trim.cord(light, tg[:, -1], 0.0014)
        trim.cord(ink, tg[:, -3], 0.0012)

        def vamp_point(s, t):
            return tongue(s * (0.024 - 0.005 * t), 0.035 + 0.792 * t) + np.array(
                [0.0, 0.0, 0.002]
            )

        for s in (-1, 1):
            path = np.stack([vamp_point(s, t) for t in np.linspace(0, 1, 43)])
            trim.cord(patch, path, 0.007, depth=0.0028, axis=(1, 0, 0))
            trim.cord(thread, path + [s * 0.005, 0, 0.002], 0.00052)
            for i in range(eyelets):
                t = i / (eyelets - 1)
                c = vamp_point(s, t) + [0, 0, 0.003]
                n = ff.unit(
                    path[min(len(path) - 1, int(t * 42) + 1)]
                    - path[max(0, int(t * 42) - 1)]
                )
                trim.link(metal, c, [0.0037, 0, 0], n * 0.0037, 0.00076)
                if i == eyelets - 1:
                    continue
                a = np.linspace(0, 1, 23)
                q = np.array(
                    [vamp_point(s * (1 - 2 * g), t + g / (eyelets - 1)) for g in a]
                )
                q[:, 2] += 0.004 + (0.005 + 0.002 * s) * np.sin(pi * a)
                trim.cord(lace, q, 0.0025, depth=0.0011, axis=[0, 1, 0.4])
        top = tongue(0, 0.86) + [0, 0, 0.01]
        for s in (-1, 1):
            a = np.linspace(0, tau, 43)
            trim.cord(
                lace,
                top
                + np.c_[
                    s * 0.019 * (1 - np.cos(a)),
                    0.008 * np.sin(a),
                    0.004 * np.sin(a) - 0.004 * (1 - np.cos(a)),
                ],
                0.002,
                depth=0.0015,
            )
            t = np.linspace(0, 1, 30)
            trim.cord(
                lace,
                top
                + np.c_[
                    s * 0.044 * t,
                    -0.028 * t**1.4,
                    -0.025 * t**1.5 + 0.004 * np.sin(t * pi),
                ],
                0.0023,
                depth=0.0015,
            )
        # Place the side applique on the evaluated last, mirroring per side.
        if applique:
            for s in (-1, 1):

                def quarter(t, z):
                    y = y0 + t * L
                    p = hit(
                        ankle[0] + s * 0.22,
                        y,
                        z,
                        [ankle[0] + s * 0.047, y, z],
                        (-s, 0, 0),
                    )
                    p[0] += s * 0.001
                    return p

                a = np.linspace(0.17 * pi, -1.95 * pi, 65)

                u = 0.508 + np.cos(a) * np.linspace(0.006, 0.069, len(a))
                z = 0.032 + np.sin(a) * np.linspace(0.003, 0.016, len(a))
                t = np.linspace(0, 1, 60)[1:]
                us = np.r_[u, u[-1] + (0.907 - u[-1]) * t]
                zs = np.r_[z, z[-1] + 0.017 * t + 0.005 * np.sin(t * 2.7 * pi)]
                curl = np.stack([quarter(i, j) for i, j in zip(us, zs)])
                width = np.r_[
                    np.linspace(0.002, 0.007, len(a)), 0.007 * (1 - 0.62 * t**3)
                ]
                trim.cord(light, curl, 0.0026, depth=width, axis=(s, 0, 0), segments=12)
        out.append(
            trim.object("Quarter | eyelets, laces and scroll " + side, rig, weights)
        )
    return out
