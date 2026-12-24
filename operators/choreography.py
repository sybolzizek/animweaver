"""Offline search for diverse two-handed tool paths under a moving obstacle."""

import numpy as np
from scipy.stats import qmc
from .tool_path import carry_path


def propose(origin, velocity, target, *, radius=0.085, length=1.86, seed=11, budget=12):
    """Sample evasion lanes, depth, contact end, attack plane, travel and timing.
    Local -Y stage, crossing threats travelling +Y, terminal return to guard.
    """
    o, v, g = (np.asarray(x, float) for x in (origin, velocity, target))
    if (
        any(x.shape != (3,) or not np.isfinite(x).all() for x in (o, v, g))
        or v[1] <= 0
        or not np.isfinite([radius, length]).all()
        or radius <= 0
        or budget < 1
        or length <= 0
    ):
        raise ValueError("invalid stage")
    at = -o[1] / v[1]
    if not 0.95 <= at <= 3:
        raise ValueError("allow time to evade")
    crossing = o + at * v
    for i, u in enumerate(qmc.LatinHypercube(7, seed=seed).random(budget)):
        side = (1, -1, 0)[i % 3]
        end = 1 if (side or (1 if i % 2 else -1)) > 0 else -1
        shift = side * (0.225 + radius + 0.085 * u[0]) + crossing[0]
        drop = (
            0.12 + 0.10 * u[1]
            if side
            else np.clip(1.70 - crossing[2] + radius, 0.26, 0.43)
        )
        depth = (u[2] - 0.25) * 0.16
        reach = 0.385 + 0.075 * u[3]
        dist = np.hypot(length / 2, reach)
        x = shift * 0.86 + 0.04 * end
        y = g[1] + np.sqrt(max(0.05, dist**2 - (g[0] - x) ** 2))
        bearing = np.arctan2(g[1] - y, g[0] - x)
        spin = bearing - np.arctan2(-reach, end * length / 2)
        loft = (u[4] - 0.5) * 1.25
        yaw0 = -spin * (0.16 + 0.40 * u[5])
        hit = round((at + 1.26 + 0.52 * u[6]) * 24) / 24
        load = hit - 0.58
        settle = hit + 0.85
        # Four constraints on foot placement: evade, gather, step into range, recover.
        lead = 0 if end == 1 else 1
        front = 1 - lead
        feet = np.zeros((2, 2))
        steps = []

        def plant(which, a, e, xy, angle):
            delta = np.asarray(xy) - feet[which]
            if np.linalg.norm(delta) > 0.038 or abs(angle) > 0.14:
                steps.append((which, a, e, delta, angle))
                feet[which] = xy

        if side:
            plant(lead, at - 0.63, at - 0.24, [shift, depth], end * 0.22)
            plant(front, at + 0.04, at + 0.38, [shift * 0.78, depth], -end * 0.31)
        plant(front, load - 0.18, hit - 0.31, [x, y - 0.135], spin * 0.48)
        plant(lead, hit + 0.27, settle - 0.13, [x, y + 0.085], spin * 0.32)
        # End-effector plane passes through the target at the event.
        guard = [0, 0, -0.06, 0, 0.09, 0, 0.38, 0.30, 0, 0.42 * end]
        recover = [x, y, -0.07, spin * 0.2, 0.07, 0, 0.38, 0.30, spin * 0.2, 0.42 * end]
        t = [
            0,
            at - 0.80,
            at - 0.52,
            at - 0.10,
            at + 0.12,
            load - 0.21,
            load,
            hit - 0.25,
            hit,
            hit + 0.25,
            settle,
            settle + 0.47,
            at + 3.5,
        ]
        q = [
            guard,
            guard,
            [-shift * 0.14, 0.02, -0.11, 0, 0.19, 0, 0.36, 0.22, 0, 0.16 * end],
        ]
        for frac in [0.92, 1]:
            q.append(
                [
                    shift * frac,
                    depth,
                    -drop,
                    -end * 0.43,
                    0.33 if side else 0.77,
                    side * 0.38,
                    0.34,
                    0.16,
                    -end * 0.36,
                    0,
                ]
            )
        # Convert a hip-relative vertical clearance to the tilted torso frame.
        for pose in q:
            pitch = pose[4]
            pose[7] = max(
                pose[7], 0.09 + (0.10 + pose[6] * np.sin(pitch)) / np.cos(pitch)
            )
        q.extend(
            [
                [
                    shift * 0.87,
                    depth,
                    -0.09,
                    yaw0 * 0.55,
                    0.14,
                    0,
                    0.39,
                    0.31,
                    yaw0 * 0.58,
                    loft * 0.6,
                ],
                [x, depth, -0.14, yaw0, 0.24, -0.13 * end, 0.375, 0.33, yaw0, loft],
                [
                    x,
                    (depth + y) / 2,
                    -0.18,
                    spin * 0.15,
                    0.19,
                    0,
                    0.465,
                    0.32,
                    spin * 0.03,
                    loft * 0.76,
                ],
                [
                    x,
                    y,
                    -0.14,
                    spin * 0.83,
                    0.15,
                    0.05 * end,
                    reach,
                    g[2] - 0.64,
                    spin,
                    0,
                ],
                [
                    x,
                    y,
                    -0.15,
                    spin * 1.09,
                    0.16,
                    end * 0.08,
                    0.39,
                    0.30,
                    spin * 1.34,
                    -loft * 0.72,
                ],
                [x, y, -0.1, spin * 0.43, 0.12, 0, 0.36, 0.26, spin * 0.6, 0.19 * end],
                recover,
                recover,
            ]
        )
        yield (
            dict(
                times=t,
                controls=q,
                steps=steps,
                length=length,
                tip_event=(hit, end, g, 0.37),
            ),
            (side, end, loft),
        )


def measure(a, origin, velocity, radius, target, end):
    points = a["mass_points"]
    ball = origin + np.arange(len(points))[:, None] / 24 * velocity
    gap = (
        np.linalg.norm(points[:, :3] - ball[:, None], axis=2)
        - [0.17, 0.185, 0.125]
        - radius
    )
    r = ball - a["tool"]
    along = np.clip((r * a["axis"]).sum(1), -a["length"] / 2, a["length"] / 2)
    tool_gap = np.linalg.norm(r - along[:, None] * a["axis"], axis=1) - radius - 0.022
    # Probe the thigh and knee line segments, not just the hands.
    start = points[:, [3, 9]]
    knee = points[:, [4, 10]] * 2 - points[:, [5, 11]]
    samples = np.linspace(0, 1, 6)[None, None, :, None]
    u = (start[:, :, None] * (1 - samples) + knee[:, :, None] * samples).reshape(
        len(points), -1, 3
    ) - a["tool"][:, None]
    axis = a["axis"][:, None]
    closest = np.clip(
        (u * axis).sum(-1, keepdims=True), -a["length"] / 2, a["length"] / 2
    )
    knee_gap = np.min(np.linalg.norm(u - closest * axis, axis=-1)) - 0.092
    tip = a["tool"] + end * a["axis"] * a["length"] / 2
    dist = np.linalg.norm(tip - target, axis=1)
    k = dist.argmin()
    speed = np.linalg.norm(np.gradient(tip, axis=0), axis=1)
    settle = np.max(speed[-6:]) * 24
    return dict(
        knee_gap=float(knee_gap),
        error=float(dist[k]),
        gap=float(min(gap.min(), tool_gap.min())),
        margin=float(a["margin"].min()),
        ik=float(a["residual"].max()),
        floor=float(
            np.min(a["tool"][:, 2] - abs(a["axis"][:, 2]) * a["length"] / 2 - 0.022)
        ),
        speed=float(speed[k] * 24),
        rest=float(settle),
        frame=int(k + 1),
    )


def choose(rows, count):
    """Farthest-point selection in solved motion space with a quality prior."""
    rows = list(rows)
    keep = []
    while rows and len(keep) < count:

        def rank(row):
            diff = min((np.linalg.norm(row[1] - prev[1]) for prev in keep), default=0)
            return row[0] + min(diff, 6)

        index = max(range(len(rows)), key=lambda i: rank(rows[i]))
        keep.append(rows.pop(index))
    return keep


def compose(
    core,
    targets,
    origin,
    velocity,
    target,
    *,
    radius=0.085,
    length=1.86,
    mass=2.4,
    volume=None,
    stoop=0,
    budget=12,
    count=3,
    seed=11,
    generator=propose,
    preference=None,
):
    """A generator yields (carry_path kwargs, (lane, tool_end, loft)).
    An optional preference(metrics, solution) adds a scalar after hard checks.
    """
    if count < 1 or count > budget:
        raise ValueError("count must be between one and budget")
    o, v, g = map(lambda x: np.asarray(x, float), (origin, velocity, target))
    log = []
    pool = []
    for i, (recipe, (side, end, loft)) in enumerate(
        generator(o, v, g, radius=radius, length=length, seed=seed, budget=budget)
    ):
        if i >= budget:
            break
        row = dict(index=i, lane=side, end=end, loft=float(loft))
        log.append(row)
        try:
            a = carry_path(
                core, targets, **recipe, mass=mass, volume=volume, stoop=stoop
            )
        except ValueError as ex:
            row["reject"] = str(ex)
            continue
        m = measure(a, o, v, radius, g, end)
        row.update(m)
        if (
            not np.isfinite(list(m.values())).all()
            or m["error"] > 0.045
            or m["knee_gap"] < 0
            or m["gap"] < 0.015
            or m["ik"] > 0.004
            or m["floor"] < 0.025
            or m["margin"] < 0
            or m["rest"] > 0.35
        ):
            row["reject"] = "constraints"
            continue
        q = a["solved"]

        # Compare the same number of phases even with variable-length proposals.
        def phases(step):
            nominal = round(((-o[1] / v[1]) + 3.5) * 24)
            return np.rint(
                np.arange(0, nominal + 1, step) * ((len(q) - 1) / nominal)
            ).astype(int)

        descriptor = np.r_[
            side * 2.6,
            q[phases(8), 0:3].ravel() * 1.7,
            a["axis"][phases(8)].ravel() * 0.5,
            a["tool"][phases(8), 2],
            a["feet"][phases(12), :, 1].ravel(),
        ]
        score = (
            min(0.1, m["gap"]) * 2
            - 12 * m["error"]
            - 0.3 * m["rest"]
            + 0.035 * m["speed"]
        )
        a.update(
            ball=o + np.arange(len(q))[:, None] / 24 * v,
            ball_radius=radius,
            target=g,
            end=end,
            contact=m["frame"],
            candidate=i,
            lane=side,
        )
        if preference is not None:
            score += float(preference(row.copy(), a))
            if not np.isfinite(score):
                raise ValueError("nonfinite preference")
        row["score"] = float(score)
        pool.append((score, descriptor, a))
    return [a for _, _, a in choose(pool, count)], log
