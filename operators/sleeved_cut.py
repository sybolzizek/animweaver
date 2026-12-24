"""Set-in sleeves on a measured split bodice. Metres, Z up, front -Y."""

import numpy as np
from .pattern_cut import section
from .tailoring import Pattern


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


def block(
    points,
    bones,
    *,
    ease=0.027,
    drop=0.045,
    fullness=0.065,
    length=0.55,
    cuff=0.043,
    set_in=False,
):
    """A-pose torso and arm chain (shoulder, elbow, wrist) per side, plus neck base."""
    neck = np.array(bones["neck"])
    sh = np.mean([abs(bones[k][0][0]) for k in ("L", "R")])
    top = neck[2] - 0.014
    pit = top - sh * 1.21
    low = top - length
    box = section(points, pit - 0.024, 0.02, xlim=(-sh, sh))
    w = max(abs(box[:, 0])) + ease
    cy = box[:, 1].mean()
    depth = np.ptp(box[:, 1]) * 0.5 + ease
    collar = section(points, top + 0.033, 0.013)
    r = np.ptp(collar[:, 0]) * 0.5 + 0.019
    p = Pattern()
    panels = {}
    n = 12
    m = 16
    split = 5
    # Upper boundary shared by the front/back blocks outside the neckline.
    for side, s in [("L", 1), ("R", -1)]:
        shoulder, elbow, wrist = map(np.array, bones[side])
        for front, sign in [("front", -1), ("back", 1)]:
            v, u = np.meshgrid(np.arange(33), np.linspace(0, 1, m + 1), indexing="ij")
            t = np.minimum(v / n, 1)
            ang = t * np.pi
            corner = sh + 0.032
            outer = corner + (w - corner) * t - 0.020 * np.sin(ang)
            yedge = cy + sign * 0.087 * np.sin(ang)
            a = u * np.pi / 2
            nx = r * np.sin(np.minimum(u * m / split, 1) * np.pi / 2) + (
                corner - r
            ) * np.maximum(u * m - split, 0) / (m - split)
            ny = np.cos(np.minimum(u * m / split, 1) * np.pi / 2)
            blend = (1 - t) ** 2
            x = outer * np.sin(a) * (1 - blend) + nx * blend
            y = (
                cy
                + sign
                * (
                    depth * np.cos(a) * (1 - blend)
                    + (0.076 if sign < 0 else 0.059) * ny * blend
                )
                + (yedge - cy) * np.sin(a) ** 3
            )
            z = (
                top
                - (top - pit) * t
                - (0.045 if sign < 0 else 0.009) * ny * blend
                + 0.014 * np.sin(a) * blend
            )
            z -= np.maximum(v - n, 0) / (32 - n) * (pit - low + drop * np.cos(a))
            xyz = np.stack((s * x, y, z), -1)
            # Draft chest width from elliptical quarter girth. Back box pleat intake
            # tapers into the yoke. Cut armhole and neck from opposite margins.
            width = np.pi / 4 * (w + depth)
            extra = fullness * width * (1 if sign > 0 else 0.4)
            fx = u * (width + extra) - 0.023 * np.sin(ang) * u**3
            fx -= blend * (u * (width + extra) - u * corner)
            if sign > 0:
                fx += extra * (1 - np.exp(-10 * u)) * np.minimum(
                    v / 7, 1
                ) - extra * u * np.minimum(v / 7, 1)
            fy = top - z
            key = front + side
            panels[key] = p.panel(key, np.stack([fx, fy], -1), xyz, flip=s * sign > 0)
        f, b = panels["front" + side], panels["back" + side]
        p.sew(f[n:, -1], b[n:, -1])
        p.sew(f[0, split:], b[0, split:])
        rim = np.r_[f[n::-1, -1], b[1 : n + 1, -1]]
        root = p.arrays()[1][rim]
        q = np.linspace(-np.pi, np.pi, 2 * n + 1)
        A = unit(elbow - shoulder)
        B = unit(wrist - elbow)
        la, lb = map(np.linalg.norm, (elbow - shoulder, wrist - elbow))
        extent = la + lb - 0.017
        rows = []
        for t in np.linspace(0, 1, 29):
            along = t * extent
            h = np.clip((along - la + 0.075) / 0.15, 0, 1)
            axis = unit((1 - h) * A + h * B)
            up = unit(np.cross(axis, [0, s, 0]))
            across = unit(np.cross(up, axis)) * s
            cen = shoulder + A * min(along, la) + B * max(0, along - la)
            rad = np.interp(
                t, [0, 0.26, 0.55, 0.87, 1], [0.082, 0.078, 0.067, 0.061, cuff]
            )
            ring = cen + rad * (np.cos(q[:, None]) * up + np.sin(q[:, None]) * across)
            k = min(1, along / 0.157)
            if set_in:
                # Upper sleeve starts at a slanted armscye. Avoid reversing the
                # short inside seam by advancing each generator from its own cap.
                end = min(0.19, la * 0.88)
                if along < end:
                    radial = (
                        np.cos(q[:, None]) * unit(np.cross(A, [0, s, 0]))
                        + np.sin(q[:, None])
                        * unit(np.cross(unit(np.cross(A, [0, s, 0])), A))
                        * s
                    )
                    target = (
                        shoulder
                        + end * A
                        + np.interp(
                            end / extent,
                            [0, 0.26, 0.55, 0.87, 1],
                            [0.082, 0.078, 0.067, 0.061, cuff],
                        )
                        * radial
                    )
                    progress = along / end

                    mid = (target + root) * 0.5 + radial * 0.023 * (
                        1 + np.cos(q[:, None])
                    ) * 0.5
                    ring = (
                        (1 - progress) ** 2 * root
                        + 2 * progress * (1 - progress) * mid
                        + progress**2 * target
                    )
                k = 1
            rows.append((1 - k) * root + k * ring)
        t = np.linspace(0, 1, len(rows))[:, None]
        fw = np.interp(t, [0, 0.52, 0.88, 1], [0.234, 0.213, 0.193, cuff * np.pi])
        flat = np.stack(
            [q / np.pi * fw, extent * 1.055 * t - (0.112 * np.cos(q)) * (1 - t)], -1
        )
        arm = p.panel("sleeve" + side, flat, np.array(rows), flip=s < 0)
        p.sew(arm[0], rim)
        p.sew(arm[1:, 0], arm[1:, -1])
    for k in ["front", "back"]:
        p.sew(panels[k + "L"][:, 0], panels[k + "R"][:, 0])
    return p, split


def mounts(pattern, split):
    neckline = np.concatenate(
        [
            pattern.parts[k + s][0][0, : split + 1]
            for k in ("front", "back")
            for s in "LR"
        ]
    )
    return {"neck": neckline, **{s: pattern.parts["sleeve" + s][0][-1] for s in "LR"}}
