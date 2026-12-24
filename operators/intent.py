"""Sparse effector targets with support enumeration for registered MakeHuman rigs."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation
from .body_tasks import act, local_keys, origins, regional, prepare, curl
from .mh_core import read_core
from .stance import hinge, basis


def ease(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def rot(x=0, y=0, z=0):
    return Rotation.from_euler("xyz", xyz(x, y, z)).as_matrix()


def trajectory(seed, residual, weights, iterations=18):
    """Block local derivatives plus joint second differences, damped Gauss Newton."""
    x = seed.copy()
    n, d = x.shape
    D = np.kron(np.diff(np.eye(n), n=2, axis=0), np.diag(weights))
    H = D.T @ D

    def energy(q):
        return np.sum(residual(q) ** 2) + np.sum((D @ q.ravel()) ** 2)

    value = energy(x)
    damp = 1.0
    for _ in range(iterations):
        r = residual(x)
        J = np.stack(
            [(residual(x + delta) - r) * 1e5 for delta in np.eye(d) * 1e-5], axis=-1
        )
        A = H.copy()
        for i, block in enumerate(J.transpose(0, 2, 1) @ J):
            sl = slice(i * d, (i + 1) * d)
            A[sl, sl] += block + damp * np.eye(d)
        g = H @ x.ravel() + np.einsum("nid,ni->nd", J, r).ravel()
        step = np.linalg.solve(A, g).reshape(x.shape)
        for scale in (1, 0.5, 0.2, 0.05):
            q = x - scale * step
            score = energy(q)
            if score < value:
                x, value = q, score
                damp = max(0.01, damp * 0.5)
                break
        else:
            damp *= 10
        if np.max(abs(step)) < 1e-5:
            break
    return x, value


def plans(advance):
    yield "plant", 0, 0.0, 0.0
    yield "heels", 0, 0.0, 0.46
    yield "tiptoe", 0, 0.0, 0.68
    for sign in (1, -1):
        for stride in (0.68, 1.0):
            yield ("L" if sign == 1 else "R") + str(stride), sign, stride * advance, 0.0


def solve(
    core,
    targets,
    *,
    point=None,
    ceiling=None,
    axis=(0, -1, 0),
    side="R",
    closed=False,
    volume=None,
    stoop=0,
    frames=65,
    peak=32,
    impulse=None,
):
    """A point for the fingertips or closed knuckle, or a temporary overhead clearance.
    One reversible step or bilateral heel lift. 24 Hz, metres, -Y forward.
    """
    if (
        (point is None) == (ceiling is None)
        or side not in ("L", "R")
        or peak < 16
        or frames - peak < 16
    ):
        raise ValueError("Specify one event and leave time for support transitions")
    aim = np.array(axis, float)
    if not np.isfinite(aim).all() or aim.shape != (3,) or np.linalg.norm(aim) < 1e-7:
        raise ValueError("direction")
    aim /= np.linalg.norm(aim)
    duck = ceiling is not None
    goal = np.asarray(point if not duck else [0, 0, ceiling], float)
    if goal.shape != (3,) or not np.isfinite(goal).all():
        raise ValueError("target")
    skin, faces, b, w = read_core(core, targets)
    region, soft = regional(skin, b, w, **(volume or {}))

    def h(k):
        return b[k][1]

    suffix = "." + side
    sign = 1 if side == "L" else -1
    hip = (h("upperleg01.L") + h("upperleg01.R")) / 2

    def chain(s, *bones):
        return np.array([h(k + s) for k in bones])

    def length(c):
        return np.linalg.norm(np.diff(c, axis=0), axis=1).sum()

    legs = [chain(s, "upperleg01", "lowerleg01", "foot") for s in (".L", ".R")]
    arms = [chain(s, "upperarm01", "lowerarm01", "wrist") for s in (".L", ".R")]
    arm = length(arms[side == "R"])
    hand = (h("finger3-1" + suffix) if closed else b["finger3-3" + suffix][2]) - h(
        "wrist" + suffix
    )
    wrist = goal - aim * np.linalg.norm(hand)
    motion = {}
    rest_wrist = wrist.copy()
    if impulse is not None:
        from .impulse import transfer, schedule
        from .payload import mass_from_shell

        if duck or not closed or not np.allclose(aim, [0, -1, 0]):
            raise ValueError("Impulse mode requires a forward knuckle target")
        mass = mass_from_shell(skin + region, faces)
        travel = np.clip(-wrist[1] - 0.43, 0.26, 0.64)
        motion = transfer(mass, travel, frames=frames, **impulse)
        phase, load, progress, power = schedule(motion, frames, peak)
        reserve = 0.025 + 0.078 * power
        wrist = wrist + aim * reserve
    top = skin[:, 2].max()
    crown = np.array([0, h("head")[1], top])
    high = not duck and aim[2] > 0.5
    knots = np.linspace(0, frames - 1, 17)
    knots[8] = peak
    if not np.all(np.diff(knots) > 0):
        raise ValueError("event must be near mid-clip")

    def channels(t, plan):
        _, step, stride, pitch = plan
        u = (t - peak) / np.where(t < peak, peak, frames - 1 - peak)
        a = abs(u)
        drive = (
            ease((0.72 - a) / 0.58)
            if high
            else (
                ease((0.58 - a) / 0.39)
                if duck
                else ease(
                    (np.where(u < 0, 0.27, 0.42) - a) / np.where(u < 0, 0.27, 0.42)
                )
            )
        )
        wind = ease((u + 0.84) / 0.35) * ease((-u - 0.04) / 0.4)
        contact = ease((0.90 - a) / 0.43)
        swing = np.sin(np.pi * contact) ** 2
        feet = []
        for j, c in enumerate(legs):
            swingfoot = step == 1 - 2 * j
            F = rot(x=pitch * drive)
            pivot = c[2].copy()
            pivot[1] = h("toe2-1." + "LR"[j])[1] - 0.027
            pivot[2] = 0
            goal = (
                pivot
                + act(F, c[2] - pivot)
                + xyz(0, -stride * contact, 0.085 * swing) * swingfoot
            )
            if pitch:
                sole = skin[(skin[:, 2] < 0.045) & (skin[:, 0] * (1 - 2 * j) > 0)]
                goal[:, 2] = -((sole - c[2]) @ F[:, 2, :].T).min(axis=0)
            feet.append((goal, F))
        return drive, wind, contact, swing, feet

    def fk(q):
        x, y, z, yaw, pitch, lean, twist, lift, pro = q.T
        P = rot(z=yaw)
        T = rot(pitch, lean, twist)
        N = rot(0.34 * pitch - 0.37 * high * lift, 0.4 * lean, 0.22 * twist)
        S = T @ rot(y=-sign * lift, z=-sign * pro)
        root = hip + xyz(x, y, z)
        spine = root + act(P, h("spine04") - hip)
        clav = spine + act(T, h("clavicle" + suffix) - h("spine04"))
        shoulder = clav + act(S, h("upperarm01" + suffix) - h("clavicle" + suffix))
        head = spine + act(T, h("neck01") - h("spine04")) + act(N, crown - h("neck01"))
        return root, P, T, N, S, shoulder, head

    def optimize(plan):
        _, step, stride, heels = plan
        d, wind, c, swing, feet = channels(knots, plan)
        guard = closed or duck
        seed = xyz(
            -step * 0.093 * swing,
            -stride * 0.5 * c,
            -0.038 - 0.042 * guard - 0.19 * d * duck + 0.048 * d * high - 0.038 * wind,
        )
        turn = -sign * (d - 0.46 * wind) * closed
        seed = np.column_stack(
            [
                seed,
                0.32 * turn,
                np.deg2rad(stoop) + 0.46 * duck * d + 0.18 * closed * d,
                -sign * 0.14 * d * high,
                0.72 * turn,
                0.47 * d * high,
                0.27 * d * closed,
            ]
        )
        base = (feet[0][0] + feet[1][0])[:, :2] / 2
        base[:, 1] -= 0.036 + 0.22 * heels * d
        base[:, 0] -= step * 0.158 * swing

        def cost(q):
            root, P, T, N, S, shoulder, head = fk(q)
            # Trunk-weighted projection proxy and conservative reachable chain lengths.
            com = (0.7 * root + 0.3 * head)[:, :2]
            errors = [
                (q - seed) * [9, 8, 8, 2, 2, 2, 2, 1.8, 2],
                (com - base) * np.column_stack([8 + 17 * swing, 10 + 9 * swing]),
            ]
            for leg, (foot, F) in zip(legs, feet):
                span = np.linalg.norm(root + act(P, leg[0] - hip) - foot, axis=1)
                errors.append(950 * np.maximum(0, span - length(leg) + 0.004))
            if duck:
                errors.append(
                    160 * np.maximum(0, head[:, 2] + 0.025 - goal[2]) * (d > 0.97)
                )
            else:
                gap = np.linalg.norm(wrist - shoulder, axis=1) - arm
                errors.append(240 * np.maximum(0, gap + 0.003) * (d > 0.999))
                errors.append(25 * (gap + 0.013) * (d > 0.999))
            errors.append(
                60 * np.maximum(0, abs(q[:, 3:]) - [0.65, 0.88, 0.6, 1.12, 0.76, 0.65])
            )
            return np.column_stack(errors)

        q, value = trajectory(seed, cost, [20, 20, 22, 2, 3, 3, 2, 2, 2])
        return value + 5 * bool(step) + 6 * heels, q

    trials = [
        (*optimize(plan), plan) for plan in plans(np.clip(-wrist[1] - 0.43, 0.21, 0.49))
    ]
    score, q, plan = min(trials, key=lambda item: item[0])
    t = np.arange(frames)
    d, wind, c, swing, feet = channels(t, plan)
    spline = CubicSpline(knots, q, bc_type="clamped")
    pose = spline(t)
    if motion:
        _, _, _, _, feet = channels(phase, plan)
        baseline = spline(phase)
        # At a planted stance, map each coupled mass onto its own FK group.
        ready = (spline(0.54 * peak) + spline(peak + 0.46 * (frames - 1 - peak))) * 0.5
        neutral = ready.copy()
        neutral[3:] = [0, np.deg2rad(stoop), 0, 0, 0, 0]
        reset = ease(
            np.minimum(phase / peak, (frames - 1 - phase) / (frames - 1 - peak)) / 0.54
        )
        baseline[:, 3:] = neutral[3:]
        baseline[:, 2] += 0.038 * reset
        baseline[:, 1] += 0.05 * load * power
        baseline[:, 2] -= 0.06 * load * power
        baseline[:, 3] -= 0.24 * load * power * (-sign)
        baseline[:, 6] -= 0.44 * load * power * (-sign)
        baseline[:, 4] += 0.15 * load * power
        mix = np.clip(
            progress[:, [0, 0, 0, 0, 1, 1, 1, 2, 2]] / (1 + reserve / travel), 0, 1.15
        )
        # Follow through when external contact disappears, then brake.
        pose = baseline + (spline(peak) - baseline) * mix
        follow = np.maximum(0, progress[:, 3] - 1) * power
        pose[:, 6] += 0.52 * follow * (-sign)
        pose[:, 4] += 0.30 * follow
        pose[:, 1] -= 0.09 * follow
        d = np.clip(progress[:, 3], 0, 1)
        wind = load
    root, P, T, N, S, shoulder, head = fk(pose)
    move = root - h("root") - act(P, hip - h("root"))
    # Final interpolation can overshoot a stance leg even with feasible knots.
    for leg, (target, _) in zip(legs, feet):
        rel = act(P, leg[0] - hip)
        horizontal = np.linalg.norm((root + rel - target)[:, :2], axis=1)
        cap = (
            target[:, 2]
            - rel[:, 2]
            + np.sqrt(np.maximum(0, length(leg) ** 2 - horizontal**2))
        )
        move[:, 2] -= np.maximum(0, root[:, 2] - cap)
        head[:, 2] -= np.maximum(0, root[:, 2] - cap)
        root[:, 2] = np.minimum(root[:, 2], cap)
    R = {"root": P, "spine04": T, "neck01": N, "clavicle" + suffix: S}
    pts = origins(b, R, move)
    errors = []
    data = {}
    for j, s in enumerate((".L", ".R")):
        sg = 1 - 2 * j
        leg = legs[j]
        foot, F = feet[j]
        _, got, R["upperleg01" + s], R["lowerleg01" + s] = hinge(
            leg,
            pts["upperleg01" + s],
            foot,
            act(P, [sg * 0.17, -1, 0]),
            rest_pole=[0, -1, 0],
        )
        errors.append(np.linalg.norm(got - foot, axis=1))
        R["foot" + s] = F
        a = arms[j]
        start = pts["upperarm01" + s]
        size = length(a)
        if closed or duck:
            free = start + act(
                T, xyz(-sg * 0.065, -0.23 - 0.04 * wind, 0.014 - 0.065 * wind)
            )
        else:
            free = start + act(
                T, xyz(sg * 0.07, -0.105 - 0.085 * wind, -size * 0.91 + 0.09 * wind)
            )
        drive = d if s == suffix and not duck else d * 0
        # Arc the hand forward rather than passing through the torso.
        path = (
            free
            + (wrist - free) * drive[:, None]
            + xyz(0.04 * sg, -0.31 * high, 0.055 * closed)
            * np.sin(np.pi * drive[:, None])
        )
        if motion and s == suffix:
            # Absolute forward travel near contact. Keep guard attached during the step.
            target = rest_wrist + (motion["distance"][:, 3, None] - travel) * aim
            path = (
                free
                + (rest_wrist - free) * drive[:, None]
                + xyz(0.03 * sg, 0, 0.026) * np.sin(np.pi * drive[:, None])
            )
            path += (target - path) * ease((drive - 0.45) / 0.43)[:, None]
        pole = act(
            T,
            xyz(
                sg * (0.47 + 0.24 * drive),
                0.66 - 0.48 * drive,
                -0.96 + drive * 0.71 * high,
            ),
        )
        _, end, R["upperarm01" + s], R["lowerarm01" + s] = hinge(
            a, start, path, pole, rest_pole=[0, 1, 0]
        )
        if s == suffix and not duck:
            neutral = R["lowerarm01" + s]
            palm = (
                basis(aim, [0, 0, 1] if not high else [0, -1, 0])
                @ basis(hand, h("finger2-1" + s) - h("finger5-1" + s)).T
            )
            diff = Rotation.from_matrix(palm @ neutral.transpose(0, 2, 1)).as_rotvec()
            R["wrist" + s] = (
                Rotation.from_rotvec(diff * drive[:, None]).as_matrix() @ neutral
            )
            data["tip"] = end + act(R["wrist" + s], hand)
    hands = prepare(core, targets, skin, 1, np.zeros(3))
    for s, sg in [("L", -1), ("R", 1)]:
        curl(hands, s, flex=sg * 1.12)
    return dict(
        **local_keys(b, R),
        **data,
        **motion,
        move=move,
        region=region,
        soft=soft,
        lag=d * 0,
        close=np.full(frames, 0.98 if closed or duck else 0.16) - 0.16 * d * high,
        grip=hands["rest"] - skin,
        plan=plan[0],
        scores=np.array([a[0] for a in trials]),
        foot_error=np.max(errors, axis=0),
        crown=head,
        goal=goal,
        peak=int(round(motion["events"][0])) if motion else peak,
    )
