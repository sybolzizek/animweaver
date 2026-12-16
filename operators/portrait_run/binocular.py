"""Bundle the two fitted optical assemblies with a common target per observation."""

import numpy as np
from scipy.optimize import least_squares


def visible_arc(ref, upper, lower, iris, count=24):
    # Sample the part of the measured iris inside the two lids.
    t = np.arange(count) * 2 * np.pi / count
    unit = np.stack([np.cos(t), np.sin(t)], axis=1)
    c = ref[iris]
    extent = np.ptp(ref[iris + 1 : iris + 5], axis=0) * 0.5
    q = c + unit * extent

    def at(ids):
        x, y = ref[ids].T
        order = x.argsort()
        return np.interp(q[:, 0], x[order], y[order])

    ok = (q[:, 1] >= at(upper)) & (q[:, 1] <= at(lower))
    if min(extent) < 1:
        ok[:] = False
    return unit, q, ok


def fixation(centers, aim):
    # Direction plus inverse distance (in inverse metres), well conditioned at infinity.
    v = np.r_[aim[:2], 1.0] - (centers - centers.mean(0)) * (aim[2] * 0.001)
    a = np.linalg.norm(v[:, :2], axis=1)
    return v[:, :2] * (np.arctan2(a, v[:, 2]) / np.maximum(a, 1.0e-12))[:, None]


def ring_directions(camera, unit):
    # The camera's down row is generally opposite to model up. Undo roll
    # and reflection while preserving the actual foreshortening in the residual.
    u, s, vt = np.linalg.svd(camera[:2, :2])
    if s[-1] < 1e-7:
        raise ValueError("Iris has no frontal support")
    return unit @ (u @ vt)


def bundle(pairs, cameras, observations, curves, confidence):
    assemblies = [p[0] for p in pairs]
    skin = [p[1] for p in pairs]
    old = np.array([p[2] for p in pairs])
    centers = np.stack([a.center for a in assemblies])
    gaps = [a.gaps(s, c) for a, s, c in zip(assemblies, skin, old)]
    data = []
    for j, (m, ref) in enumerate(zip(cameras, observations)):
        for i, sign in enumerate([1, -1]):
            a = assemblies[i]
            top, bot, k = curves[sign]
            unit, xy, ok = visible_arc(ref, top, bot, k)
            unit = ring_directions(m, unit)
            r = 5.9
            ring = (
                a.center
                + np.c_[unit * r, np.full(len(unit), np.sqrt(a.radius**2 - r * r))]
            )
            support = (
                1.0
                if confidence is None
                else np.sqrt(np.mean(confidence[j][k : k + 5]))
            )
            weight = support * (1 if j == 0 else (0.72 if m[0, 2] * sign < 0 else 0.24))
            data.append(
                (i, j, m, weight, ref[k], xy[ok], np.vstack([a.markers[:1], ring[ok]]))
            )
    n = len(cameras)
    start = np.tile(np.r_[old[:, 3:5].mean(0), 0.18], (n, 1))
    lim = np.array([a.limits for a in assemblies])

    def unpack(x):
        return x[:14].reshape(2, 7), x[14:].reshape(n, 3)

    def residual(x):
        ctrl, aim = unpack(x)
        rows = [
            (ctrl - old) / [1.55, 1.55, 0.75, 0.18, 0.18, 0.025, 0.052],
            (ctrl[0, 5:] - ctrl[1, 5:]) / [0.025, 0.04],
            (aim[:, 2] - 0.18) / 0.4,
        ]
        aligned = [fixation(centers + ctrl[:, :3], look) for look in aim]
        rows.extend(
            [(ctrl[:, 3:5] - aligned[0]) / 0.007, (aim[1:, :2] - aim[:1, :2]) / 0.055]
        )
        for a, s, c, b in zip(assemblies, skin, ctrl, gaps):
            g = a.gaps(s, c)
            rows.extend([(g - b) / 1.25, np.minimum(g - np.minimum(b, 0), 0) / 0.20])
        for i, j, m, w, c, arc, p in data:
            param = ctrl[i].copy()
            if j:
                param[3:5] = np.clip(aligned[j][i], -lim[i, 3:5], lim[i, 3:5])
            q = assemblies[i].transform(p, param) @ m[:, :3].T + m[:, 3]
            rows.extend([w * (q[0] - c) * 1.3, w * (q[1:] - arc) * 0.33])
        return np.concatenate([r.ravel() for r in rows])

    lo = np.r_[-lim.ravel(), np.tile([-0.24, -0.24, 0], n)]
    hi = np.r_[lim.ravel(), np.tile([0.24, 0.24, 1.6], n)]
    seed = np.clip(np.r_[old.ravel(), start.ravel()], lo, hi)
    fit = least_squares(residual, seed, bounds=(lo, hi), loss="soft_l1", max_nfev=26)
    new, aim = unpack(fit.x)

    def center_error(ctrl):
        return np.array(
            [
                np.linalg.norm(
                    assemblies[i].transform(p[:1], ctrl[i])[0] @ m[:, :3].T
                    + m[:, 3]
                    - c
                )
                for i, j, m, w, c, arc, p in data
                if j == 0
            ]
        )

    before_px = center_error(old)
    # Preserve the two previously accepted lid contacts during a shared step.
    for fraction in [1.0, 0.75, 0.5, 0.25, 0.0]:
        c = old + fraction * (new - old)
        after = [a.gaps(s, item) for a, s, item in zip(assemblies, skin, c)]
        if np.all(center_error(c) <= before_px + 0.85) and all(
            np.min(g - np.minimum(b, 0)) >= -0.35 for g, b in zip(after, gaps)
        ):
            break
    return c, dict(
        fraction=fraction,
        front_center_px=[before_px.tolist(), center_error(c).tolist()],
        initial=old.tolist(),
        targets=aim.tolist(),
        arc_samples=[len(row[-2]) for row in data],
        min_gaps=[float(g.min()) for g in after],
        yaw_difference_deg=[float(np.rad2deg(v[0, 3] - v[1, 3])) for v in [old, c]],
    )
