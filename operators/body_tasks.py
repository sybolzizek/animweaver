"""Registered adult carriers. SI units, Z up, facing -Y."""

import numpy as np
from scipy.spatial.transform import Rotation
from .stance import hinge, basis
from .soft_motion import lag
from .mh_core import read_core
from .hand_capture import prepare, curl


def turn(a):
    return Rotation.from_rotvec(np.asarray(a)[..., None] * [0, 0, 1]).as_matrix()


def act(R, p):
    return np.einsum("...ij,...j->...i", R, p)


def ramp(t, start, end):
    if end <= start:
        raise ValueError("Unordered phase")
    u = np.clip((t - start) / (end - start), 0, 1)
    return u * u * (3 - 2 * u)


def regional(p, bones, weights, *, belly=0.0, hip=0.0, thigh=0.0, arm=0.0, sag=0.0):
    """Additive radial offsets relative to bone centrelines in metres."""
    if not np.isfinite([belly, hip, thigh, arm, sag]).all():
        raise ValueError("Invalid volume")
    out = np.zeros_like(p)

    def h(k):
        return bones[k][1]

    x, y, z = p.T
    center = h("spine04")
    span = h("spine02")[2] - h("root")[2]
    influence = np.exp(-(((z - center[2]) / (span * 0.52)) ** 2))
    torso = sum(
        v for k, v in weights.items() if k.startswith(("spine", "root", "pelvis"))
    )
    front = ramp(center[1] - y, 0, 0.11) * torso * influence
    out[:, 1] -= belly * front
    out[:, 2] -= sag * front
    out[:, 0] += (
        hip * torso * np.tanh(x / 0.09) * np.exp(-(((z - h("root")[2]) / 0.11) ** 2))
    )
    for side in (".L", ".R"):
        for stem, tip, amount in [
            ("upperleg", "lowerleg01", thigh),
            ("upperarm", "lowerarm01", arm),
        ]:
            a = h(stem + "01" + side)
            axis = h(tip + side) - a
            u = (p - a) @ axis / (axis @ axis)
            radial = p - a - u[:, None] * axis
            w = sum(
                v for k, v in weights.items() if k.startswith(stem) and k.endswith(side)
            )
            out += (
                radial
                / np.maximum(0.001, np.linalg.norm(radial, axis=1, keepdims=True))
                * (amount * w * np.sin(np.pi * np.clip(u, 0, 1)) ** 2)[:, None]
            )
    return out, front


def step_targets(t, ankles, events, *, clearance=0.07):
    """Events specify side, lift, landing and absolute yaw. Only swing feet rotate."""
    angles = np.zeros((len(t), 2))
    lifts = angles.copy()
    last = -np.inf
    for j, start, end, yaw in events:
        if start < last or j not in (0, 1):
            raise ValueError("Overlapping step")
        u = ramp(t, start, end)
        angles[:, j] += u * (yaw - angles[-1, j])
        lifts[:, j] += clearance * 4 * u * (1 - u)
        last = end
    q = turn(angles.reshape(-1)).reshape(len(t), 2, 3, 3)
    feet = act(q, np.asarray(ankles))
    feet[:, :, 2] += lifts
    return q, feet, lifts


def paired_reach(b, root, rot, feet, footrot, wrists, poles, knees):
    """Solve independent bilateral targets with exact segment lengths."""
    measured = {}
    for j, s in enumerate((".L", ".R")):
        for names, goal, pole, restpole in [
            (("upperleg01", "lowerleg01", "foot"), feet[:, j], knees[:, j], [0, -1, 0]),
            (
                ("upperarm01", "lowerarm01", "wrist"),
                wrists[:, j],
                poles[:, j],
                [0, 1, 0],
            ),
        ]:
            a, m, e = [k + s for k in names]
            rest = np.array([b[k][1] for k in (a, m, e)])
            mid, end, rot[a], rot[m] = hinge(
                rest, root[a], goal, pole, rest_pole=restpole
            )
            measured[e] = np.linalg.norm(goal - end, axis=1)
        rot["foot" + s] = footrot[:, j]
    return measured


def origins(b, rot, translation):
    cache = {}

    def get(k):
        if k not in cache:
            parent, h, _ = b[k]
            if parent:
                p, R = get(parent)
                pos = p + act(R, h - b[parent][1])
            else:
                pos = h + translation
            cache[k] = (pos, rot.get(k, R if parent else np.eye(3)))
        return cache[k]

    return {k: get(k)[0] for k in b}


def local_keys(b, rot):
    out = {}
    for k, R in rot.items():
        par = b[k][0]
        while par and par not in rot:
            par = b[par][0]
        q = Rotation.from_matrix(
            rot[par].transpose(0, 2, 1) @ R if par else R
        ).as_quat()
        q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1))[:, None]
        out[k] = q[:, [3, 0, 1, 2]]
    return out


def transfer_task(
    core,
    targets,
    *,
    volume=None,
    stoop=0.0,
    yaw=85.0,
    fps=24,
    capture=None,
    payload=0.0,
    seat_offset=0.0,
    dynamics=None,
):
    """In-place seat and two-station study. Kinematic props, independent stance events."""
    p, faces, b, w = read_core(core, targets)
    t = np.arange(9 * fps) / fps

    def r(a, c):
        return ramp(t, a, c)

    def h(k):
        return b[k][1]

    region, soft = regional(p, b, w, **(volume or {}))
    hand = prepare(core, targets, p, 1, np.zeros(3))
    for s, sign in [("L", -1), ("R", 1)]:
        curl(hand, s, flex=sign * 0.76)
    hip = h("upperleg01.L")
    sh = h("upperarm01.L")
    H = p[:, 2].max()
    depth = -(p + region)[
        (abs(p[:, 2] - hip[2] - 0.12) < 0.08) & (abs(p[:, 0]) < 0.09), 1
    ].min()
    radius = max(0.17, depth)
    width = max(0.19, sh[0] + 0.022)
    bend = r(2.95, 4.03) - r(4.26, 5.22) + r(6.9, 7.85) - r(8.08, 8.96)
    sit = r(0.2, 1.45) - r(2.0, 2.9)
    reach = r(3.01, 4.03) - r(8.06, 8.97)
    load = r(4.26, 5.22) - r(6.9, 7.85)
    angle = np.radians(yaw)
    a = angle * r(5.34, 6.91)
    R = turn(a)
    footrot, feet, lift = step_targets(
        t,
        [h("foot.L"), h("foot.R")],
        [(0, 5.36, 5.84, angle * 0.56), (1, 5.89, 6.47, angle), (0, 6.51, 6.95, angle)],
    )
    shift = (
        -0.085 * (r(5.15, 5.43) - r(5.65, 6.02))
        + 0.085 * (r(5.68, 6.03) - r(6.28, 6.62))
        - 0.065 * (r(6.32, 6.62) - r(6.77, 7.05))
    )
    lean = r(0.08, 0.85) - r(1.02, 1.62) + r(1.7, 2.13) - r(2.23, 2.94)
    extra = {}
    if capture is not None:
        from .payload import capture_channels, mass_from_shell, supported_load

        body_mass = mass_from_shell(p + region, faces)
        ch = capture_channels(*capture, t)
        sit = ch["sit"]
        lean = ch["lean"]
        width = 0.198
        load = 0.58 * load + 0.42 * ch["load"]
        bend = 0.58 * bend + 0.42 * ch["bend"]
        loaded = r(4.15, 4.48) - r(7.71, 8.08)
        share = payload / (payload + body_mass)
        extra.update(body_mass=body_mass, payload=payload)
    elif payload:
        raise ValueError("Supply a captured task for loaded motion")
    travel = np.column_stack(
        [
            shift,
            0.30 * sit - 0.08 * lean + 0.105 * bend,
            -(0.37 * hip[2]) * sit
            - 0.206 * bend
            - 0.028
            - 0.05 * (r(5.1, 5.45) - r(6.8, 7.05)),
        ]
    )
    if capture is not None:
        travel[:, 2] += seat_offset * sit
        travel[:, 1] += np.minimum(share * 0.30, 0.056) * loaded
        travel[:, 2] -= share * 0.19 * loaded
        travel[:, 1] -= 0.055 * bend
    if dynamics is not None:
        travel[:, 1] -= dynamics.get("approach", 0.0) * bend
        travel[:, 2] += dynamics.get("approach", 0.0) * 0.35 * bend
        if "abort" in dynamics:
            sample = dynamics["abort"]

            def rewind(arr):
                return arr[sample]

            (
                travel,
                sit,
                bend,
                load,
                lean,
                reach,
                a,
                shift,
                footrot,
                feet,
                lift,
                loaded,
            ) = [
                rewind(x)
                for x in (
                    travel,
                    sit,
                    bend,
                    load,
                    lean,
                    reach,
                    a,
                    shift,
                    footrot,
                    feet,
                    lift,
                    loaded,
                )
            ]
            R = turn(a)
    centers = act(R, travel)
    move = centers + act(R, h("root")) - h("root")
    pitch = np.radians(
        stoop + lean * 31 + sit * 6 + bend * (46 - 45 * (depth - 0.16)) + load * 4
    )
    if capture is not None:
        pitch -= share * 0.36 * load
        if dynamics is not None:
            pitch += dynamics.get("approach", 0.0) * 1.55 * bend
    rot = {"root": R}
    for key, fraction in [
        ("spine05", 0.56),
        ("spine03", 0.82),
        ("spine01", 1),
        ("neck01", 0.85),
        ("head", 0.48),
    ]:
        rot[key] = (
            R @ Rotation.from_rotvec(pitch[:, None] * fraction * [1, 0, 0]).as_matrix()
        )
    pts = origins(b, rot, move)
    station = np.array([0, -(0.29 * H + radius * 0.30), hip[2] * 0.79])
    carry = np.array([0, -radius - 0.18, hip[2] + 0.112])
    if capture is not None:
        station = np.array([0.0, -0.55, 0.68])
        carry[1] = -min(0.399, radius + 0.19)
        carry[2] += min(0.04, share * 0.22)
    crate = act(R, station + load[:, None] * (carry - station))
    crate[:, 2] += (centers[:, 2] + 0.028) * load * 0.22
    crate[:, 0] += shift * load * 0.45
    if capture is not None:
        k = 3900.0 * (np.linalg.norm(sh - h("upperarm01.R")) / 0.35) ** 2
        if dynamics is None:
            crate, forces = supported_load(crate, payload, fps, loaded, stiffness=k)
        else:
            horizontal = ramp(load, 0.28, 1.0)
            crate[:, :2] = (act(R, station + horizontal[:, None] * (carry - station)))[
                :, :2
            ]
            crate[:, 0] += shift * horizontal * 0.45
            extra.update(
                goal=crate.copy(),
                shoulders=np.stack([pts["upperarm01." + s] for s in "LR"], 1),
            )
            if "carrier" in dynamics:
                crate = dynamics["carrier"][:, :3]
                forces = dynamics["load"].sum(1)
            else:
                forces = np.zeros_like(crate)
        joint = pts["spine05"]
        moment = np.cross(crate - joint, forces)
        extra.update(
            forces=forces, lumbar_load=moment, pitch=pitch, seat_offset=seat_offset
        )
    wrists = []
    poles = []
    knees = []
    for j, s in enumerate(("L", "R")):
        side = "." + s
        sign = 1 - 2 * j
        shoulder = pts["upperarm01" + side]
        length = sum(
            np.linalg.norm(h(v + side) - h(u + side))
            for u, v in [("upperarm01", "lowerarm01"), ("lowerarm01", "wrist")]
        )
        rest = basis(
            h("finger3-1" + side) - h("wrist" + side),
            h("finger2-1" + side) - h("finger5-1" + side),
        )
        palm = basis([0, -1, -0.12], [0, 0, 1]) @ rest.T
        offset = palm @ (h("finger3-1" + side) - h("wrist" + side))
        grip = crate + act(R, np.array([sign * width, 0, 0]) - offset)
        swing = np.radians(12 + 43 * sit + 19 * lean + 23 * bend)
        free = shoulder + act(
            R,
            np.column_stack(
                [
                    np.full_like(t, sign * (0.064 + max(0, radius - 0.18) * 0.6)),
                    -length * 0.943 * np.sin(swing),
                    -length * 0.943 * np.cos(swing),
                ]
            ),
        )
        target = free + (grip - free) * reach[:, None]
        if capture is not None:
            target += (
                act(R, [sign, 0, 0])
                * (0.082 * np.sin(np.pi * reach) + 0.06 * sit)[:, None]
            )
            extra["arm_moment" + s] = np.cross(grip - shoulder, forces / 2)
        wrists.append(target)
        poles.append(
            act(
                R,
                np.column_stack(
                    [
                        sign * (0.42 + 0.55 * reach),
                        1 - 0.63 * reach,
                        -0.22 - 0.61 * reach,
                    ]
                ),
            )
        )
        knees.append(act(footrot[:, j], [sign * (0.13 + max(0, depth - 0.15)), -1, 0]))
    errors = paired_reach(
        b, pts, rot, feet, footrot, *[np.stack(x, 1) for x in (wrists, poles, knees)]
    )
    for s in [".L", ".R"]:
        key = "lowerarm01" + s
        rest = basis(
            h("finger3-1" + s) - h("wrist" + s), h("finger2-1" + s) - h("finger5-1" + s)
        )
        grip = R @ basis([0, -1, -0.12], [0, 0, 1]) @ rest.T
        diff = Rotation.from_matrix(grip @ rot[key].transpose(0, 2, 1)).as_rotvec()
        rot["wrist" + s] = (
            Rotation.from_rotvec(diff * reach[:, None]).as_matrix() @ rot[key]
        )
    inertia = lag(centers[:, 2], fps=fps, frequency=3.2) - centers[:, 2]
    return dict(
        **local_keys(b, rot),
        **extra,
        move=move,
        crate=crate,
        yaw=a,
        station=station,
        width=width,
        end=turn(angle) @ station,
        region=region,
        soft=soft,
        grip=hand["rest"] - p,
        close=0.24
        + 0.76
        * (
            (r(3.95, 4.24) - r(7.86, 8.12))
            if dynamics is None or "abort" not in dynamics
            else (r(3.95, 4.24) - r(4.95, 5.25))
        ),
        lag=np.clip(inertia, -0.028, 0.028) * min(0.8, radius * 2),
        errors=np.stack(list(errors.values()), 1),
        lift=lift,
    )


def rail_fit(
    samples, hold, nominal, *, span=0.106, depth=0.109, height=0.106, gap=0.001
):
    """Fit a symmetric shell and square side rails inside an observed swept clearance.
    Samples are local xyz with frame number. Grips run parallel to Y.
    """
    from scipy.spatial import cKDTree

    p = np.asarray(samples, float)
    if (
        p.ndim != 2
        or p.shape[1] != 4
        or not np.isfinite(p).all()
        or min(span, depth, height, gap, nominal) <= 0
    ):
        raise ValueError("Invalid sweep")
    x, y, z, f = p.T
    x = np.abs(x)
    y = np.abs(y)
    body = (y <= depth + gap) & (np.abs(z) <= height + gap)
    half = min(nominal, x[body].min(initial=nominal) - gap)
    if half <= 0:
        raise ValueError("No feasible shell")
    X, Z = np.meshgrid(
        np.arange(half + 0.011, nominal + 0.002, 0.001), np.arange(-0.055, 0.056, 0.001)
    )
    grid = np.stack([X.ravel(), Z.ravel()], 1)

    def distance(mask):
        points = np.stack([x[mask], z[mask]], 1)
        unique = (
            np.unique(np.rint(points * 2000).astype(np.int32).view(np.int64))
            .view(np.int32)
            .reshape(-1, 2)
        )
        return cKDTree(unique / 2000).query(grid, p=np.inf)[0]

    active = (f >= hold[0]) & (f <= hold[1])
    if not active.any():
        raise ValueError("Missing hold")
    limit = distance(y < span + 0.002)
    contact = distance(active & (y < span))
    # Keep the lateral brackets clear along their entire span.
    posts = (y > span - 0.009) & (y < span + 0.009) & (x >= half - 0.01)
    if posts.any():
        bins = np.rint(z[posts] * 1000).astype(int)
        bound = np.full(601, np.inf)
        np.minimum.at(bound, np.clip(bins + 300, 0, 600), x[posts])
        from scipy.ndimage import minimum_filter1d

        limit = np.minimum(
            limit,
            minimum_filter1d(bound, 21)[np.rint(grid[:, 1] * 1000).astype(int) + 300]
            - grid[:, 0],
        )
    radius = np.minimum(0.016, limit - gap)
    score = (
        contact
        - radius
        + 0.1 * abs(grid[:, 0] - nominal)
        + 0.15 * abs(grid[:, 1])
        - 0.3 * radius
    )
    score[radius < 0.005] = np.inf
    i = score.argmin()
    if not np.isfinite(score[i]):
        raise ValueError("No feasible rail")
    return dict(
        half=float(half),
        x=float(grid[i, 0]),
        z=float(grid[i, 1]),
        radius=float(radius[i]),
        span=span,
        grip_gap=float(contact[i] - radius[i]),
    )
