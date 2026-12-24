"""Two-handed rigid tool tracking in a moving torso frame."""

import numpy as np
from scipy.spatial.transform import Rotation
from .preview_control import sample_path, predict
from .intent import rot, xyz, ease
from .body_tasks import act, local_keys, regional, prepare, curl, step_targets
from .stance import hinge, _dynamics
from .mh_core import read_core
from .payload import mass_from_shell
from .soft_motion import lag


def carry_path(
    core,
    targets,
    *,
    times,
    controls,
    steps,
    volume=None,
    stoop=0,
    grip_radius=0.020,
    length=1.86,
    mass=2.4,
    spacing=0.39,
    pace=1,
    attack=1,
    brake=1,
    lead=0.065,
    amplitude=1,
    horizon=14,
    world_path=None,
    tip_event=None,
    grip_track=None,
    windows=None,
    orbit=None,
    grip_fade=0.12,
    goals=(),
):
    """Controls: pelvis xyz offsets, torso yaw/pitch/roll, reach, height above hip,
    tool yaw and elevation (radians). Steps: side, lift, land, xy shift, heading.
    """
    if (
        min(length, mass, spacing, pace, brake, amplitude, grip_radius) <= 0
        or length <= spacing
        or not np.isfinite(
            [lead, amplitude, mass, spacing, length, grip_radius, pace, brake]
        ).all()
    ):
        raise ValueError("invalid tool")
    steps = list(steps)
    if (
        len(times) < 2
        or times[0] != 0
        or not np.isfinite(times).all()
        or times[-1] * 24 / pace < 2
    ):
        raise ValueError("Need a positive clip starting at zero")
    for j, a, e, xy, yaw in steps:
        if (
            not (0 <= a < e <= times[-1])
            or np.shape(xy) != (2,)
            or not np.isfinite([*xy, yaw]).all()
        ):
            raise ValueError("Invalid step")
    p, faces, b, w = read_core(core, targets)
    region, soft = regional(p, b, w, **(volume or {}))
    body = mass_from_shell(p + region, faces)

    def h(k):
        return b[k][1]

    def chain(s, *keys):
        return np.stack([h(k + s) for k in keys])

    sides = (".L", ".R")
    legs = [chain(s, "upperleg01", "lowerleg01", "foot") for s in sides]
    arms = [chain(s, "upperarm01", "lowerarm01", "wrist") for s in sides]
    hip = np.mean([c[0] for c in legs], 0)
    scale = hip[2] / 0.85
    t = np.arange(round(times[-1] * 24 / pace) + 1) / 24

    if world_path is not None:
        stamps, positions, xyzw = world_path
        if np.shape(positions) != (len(stamps), 3) or np.shape(xyzw) != (
            len(stamps),
            4,
        ):
            raise ValueError("Expected world XYZ and XYZW orientations")
        path_pos, path_rot = sample_path(
            stamps, positions, t, orientations=xyzw, pace=pace, attack=attack
        )

    def curve(shift):
        return sample_path(times, controls, t + shift, pace=pace, attack=attack)

    q = curve(0)
    if q.shape != (len(t), 10):
        raise ValueError("expected ten channels")
    q[:, 3:6] *= amplitude
    q[:, 4] += np.deg2rad(stoop)
    q[:, 7] *= scale
    q[:, 2] *= scale
    q[:, 6] *= scale
    q[:, 8:] = curve(-lead * 0.55)[:, 8:] * amplitude
    q = np.column_stack([q, 0.58 * curve(lead)[:, 3] * amplitude])
    feetR, feet, lifts = step_targets(
        t,
        np.zeros((2, 3)),
        [(j, a / pace, e / pace, yaw) for j, a, e, xy, yaw in steps],
    )
    feet += np.array([c[2] for c in legs])
    for j, a, e, xy, _ in steps:
        feet[:, j, :2] += ease((t * pace - a) / (e - a))[:, None] * xy
    feet[:, :, 2] = np.array([c[2][2] for c in legs]) + lifts
    patches = feet + np.einsum("ntij,j->nti", feetR, [0, -0.047, 0])
    weights = 1 - ease(lifts / 0.025)
    support = (patches[:, :, :2] * weights[:, :, None]).sum(1) / weights.sum(1)[:, None]
    hands = prepare(core, targets, p, 1, np.zeros(3))
    from .timed_goals import contacts as contact_schedule, solve_tracks, explain

    close = (
        contact_schedule(t, windows, fade=grip_fade)
        if windows is not None
        else np.ones((len(t), 2))
    )
    if windows is not None and orbit is None:
        raise ValueError("supply free hand bearings for release windows")
    if orbit is not None:
        if world_path is not None:
            raise ValueError("ambiguous tool space")
        angles = sample_path(times, orbit, t, pace=pace)
        if angles.shape != (len(t), 3):
            raise ValueError("tool and two hand bearings required")
    from scipy.ndimage import distance_transform_edt

    # Relax fingers and lower the free arm only once clear of a transfer.
    rest = np.zeros_like(close)
    for j in range(2):
        if np.any(close[:, j] > 0.99):
            rest[:, j] = ease(
                (distance_transform_edt(close[:, j] < 0.99) / 24 - grip_fade) / 0.28
            )
    offsets = []
    grips = np.broadcast_to([spacing / 2, -spacing / 2], (len(t), 2)).copy()
    if grip_track is not None:
        grips = sample_path(times, grip_track, t, pace=pace, attack=attack)
        if (
            grips.shape != (len(t), 2)
            or not np.isfinite(grips).all()
            or np.any(
                (abs(grips[:, 0] - grips[:, 1]) < 0.14) & (close.min(axis=1) > 0.5)
            )
            or np.max(abs(grips)) + 0.055 > length / 2
        ):
            raise ValueError("invalid sliding contacts")
    for j, s in enumerate(sides):
        sg = 1 - 2 * j
        basis_key = s[1] + "basis"
        chain_key = s[1] + "chain"
        canon = np.diag([1.0, -sg, -sg])
        hands[basis_key] = hands[basis_key] @ canon
        hands[chain_key] = hands[chain_key] @ canon
        local = np.array([hands[chain_key][2][0, 0] - 0.012, 0.0, 0.0])
        fixed = hands[s[1] + "weight"][:, 2] > 0.15
        fixed &= hands[s[1] + "finger"].sum((0, 1)) < 0.01
        samples = (p[fixed] - h("wrist" + s)) @ hands[basis_key]
        radius = grip_radius
        local[1] = np.max(
            samples[:, 1]
            + np.sqrt(
                np.maximum(0, (radius + 0.002) ** 2 - (samples[:, 0] - local[0]) ** 2)
            )
        )
        R = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
        curl(hands, s[1], flex=1.12, cylinder=(local, radius, 0.35))
        # Resolve residual contact in hand space after blending the phalanges.
        mask = hands[s[1] + "weight"][:, 2] > 0.35
        v = (hands["rest"][mask] - h("wrist" + s)) @ hands[basis_key] - local
        dist = np.linalg.norm(v[:, :2], axis=1)
        v[:, :2] *= np.maximum(1.0, (radius + 0.00015) / np.maximum(1e-8, dist))[
            :, None
        ]
        hands["rest"][mask] = h("wrist" + s) + (v + local) @ hands[basis_key].T
        offsets.append(
            (
                grips[:, j, None] * np.array([1.0, 0.0, 0.0]) - R @ local,
                R @ hands[s[1] + "basis"].T,
            )
        )

    def span(c):
        return np.linalg.norm(np.diff(c, axis=0), axis=1).sum()

    correction = np.zeros((len(t), 3))
    if tip_event is not None:
        when, side, target, width = tip_event
        if (
            side not in (-1, 1)
            or not 0 <= when <= t[-1]
            or width <= 0
            or np.shape(target) != (3,)
        ):
            raise ValueError("invalid tip event")
        key = np.argmin(abs(t - when))
        window = ease(1 - abs(t - t[key]) / width)

    def evaluate(x, details=False):
        dx, dy, dz, yaw, pitch, roll, reach, height, az, el, base = x.T
        P = rot(z=base)
        T = rot(pitch, roll, yaw)
        N = rot(0.43 * pitch, 0.35 * roll, 0.48 * yaw)
        G = rot(y=-el, z=az) if world_path is None else path_rot
        root = hip + xyz(dx, dy, dz)
        for j, c in enumerate(legs):
            v = act(P, c[0] - hip)
            dist = np.linalg.norm((root + v - feet[:, j])[:, :2], axis=1)
            root[:, 2] = -0.012 * np.logaddexp(
                -root[:, 2] / 0.012,
                -(
                    feet[:, j, 2]
                    - v[:, 2]
                    + np.sqrt(np.maximum(0, (span(c) - 0.002) ** 2 - dist**2))
                )
                / 0.012,
            )
        move = root - h("root") - act(P, hip - h("root"))
        R = {"root": P, "spine04": T, "neck01": N}
        spine = root + act(P, h("spine04") - hip)
        neck = spine + act(T, h("neck01") - h("spine04"))
        skull = neck + act(N, h("head") - h("neck01") + [0, 0, 0.045])
        center = spine + act(T, xyz(0, -reach, height - (h("spine04") - hip)[2]))
        if world_path is not None:
            center = path_pos.copy()
        hand_frames = [G, G]
        free = [None, None]
        if orbit is not None:

            def socket(bearing, extra):
                return spine + act(
                    rot(z=yaw + bearing),
                    xyz(0, -reach, height - (h("spine04") - hip)[2] + extra),
                )

            center = socket(angles[:, 0], 0)
            G = rot(y=-el, z=yaw + angles[:, 0] + az)
            hand_frames = []
            for j in range(2):
                diff = (angles[:, j + 1] - angles[:, 0] + np.pi) % (2 * np.pi) - np.pi
                phi = angles[:, j + 1]
                hand_frames.append(rot(y=-el, z=yaw + phi + az))
                free[j] = socket(phi, 0.17 - 0.19 * scale * rest[:, j])
                if np.any((close[:, j] > 0.999) & (abs(diff) > 1e-4)):
                    raise ValueError("attached hand leaves tool bearing")
        center += correction
        shoulders = [spine + act(T, a[0] - h("spine04")) for a in arms]
        # Project both grip goals together so the rod cannot stretch.
        for _ in range(5):
            for j, a in enumerate(arms):
                v = center + act(G, offsets[j][0]) - shoulders[j]
                center -= close[:, j, None] * (
                    v
                    * np.maximum(
                        0,
                        1
                        - (span(a) - 0.007)
                        / np.maximum(1e-8, np.linalg.norm(v, axis=1)),
                    )[:, None]
                )
        points = [root, (neck + spine) / 2, skull]
        residual = []
        for j, s in enumerate(sides):
            sg = 1 - 2 * j
            c = legs[j]
            start = root + act(P, c[0] - hip)
            knee, end, R["upperleg01" + s], R["lowerleg01" + s] = hinge(
                c,
                start,
                feet[:, j],
                act(feetR[:, j], [sg * 0.15, -1, 0]),
                rest_pole=[0, -1, 0],
            )
            R["foot" + s] = feetR[:, j]
            residual.append(np.linalg.norm(end - feet[:, j], axis=1))
            goal = center + act(G, offsets[j][0])
            if free[j] is not None:
                detached = free[j] + act(hand_frames[j], offsets[j][0])
                goal = goal * close[:, j, None] + detached * (1 - close[:, j, None])
            elbow, wrist, R["upperarm01" + s], R["lowerarm01" + s] = hinge(
                arms[j],
                shoulders[j],
                goal,
                act(T, [sg * 0.64, 0.39, -1])
                if orbit is None
                else act(
                    rot(z=yaw),
                    xyz(sg * 0.53, 1.0, -0.82 - 0.56 * np.cos(angles[:, j + 1])),
                ),
                rest_pole=[0, 1, 0],
            )
            R["wrist" + s] = hand_frames[j] @ offsets[j][1]
            residual.append(np.linalg.norm(wrist - goal, axis=1))
            if windows is not None and details:
                from scipy.spatial.transform import Slerp

                fore = R["lowerarm01" + s]
                local = Rotation.from_matrix(fore.transpose(0, 2, 1) @ R["wrist" + s])
                # Interpolate wrist in forearm space. Preserve both contact boundaries.
                qs = local.as_quat()
                free_ids = np.flatnonzero(close[:, j] < 0.99999)
                for part in np.split(
                    free_ids, np.flatnonzero(np.diff(free_ids) > 1) + 1
                ):
                    if not len(part):
                        continue
                    start_id = max(0, part[0] - 1)
                    end_id = min(len(t) - 1, part[-1] + 1)
                    fade = min(10, (end_id - start_id) // 2)
                    if not fade:
                        continue
                    for start, stop, q0, q1 in [
                        (start_id, start_id + fade, qs[start_id], [0, 0, 0, 1]),
                        (end_id - fade, end_id, [0, 0, 0, 1], qs[end_id]),
                    ]:
                        qs[start : stop + 1] = Slerp(
                            [0, 1], Rotation.from_quat([q0, q1])
                        )(ease(np.linspace(0, 1, fade + 1))).as_quat()
                    qs[start_id + fade : end_id - fade] = [0, 0, 0, 1]
                R["wrist" + s] = fore @ Rotation.from_quat(qs).as_matrix()
            points.extend(
                [
                    (start + knee) / 2,
                    (knee + end) / 2,
                    end,
                    (shoulders[j] + elbow) / 2,
                    (elbow + wrist) / 2,
                    wrist,
                ]
            )
        for sg in [-1, 1]:
            points.append(center + sg * G[:, :, 0] * length / np.sqrt(12))
        pts = np.stack(points, 1)
        if not details:
            return pts
        return pts, R, move, center, G, np.array(residual).T

    masses = np.r_[
        body
        * np.array(
            [0.17, 0.325, 0.081] + [0.103, 0.05, 0.014, 0.025, 0.016, 0.004] * 2
        ),
        mass / 2,
        mass / 2,
    ]
    corrected = predict(
        q,
        evaluate,
        masses,
        support,
        [0.06, 0.055, 0.045, 0.095, 0.10, 0.12, 0.035, 0.04, 0.095, 0.08, 0.08],
        horizon=horizon,
        brake=brake,
    )

    def tracks(points):
        mid = (points[:, -1] + points[:, -2]) / 2
        delta = (points[:, -1] - mid) * np.sqrt(3)
        names = ["pelvis", "chest", "head"] + [
            k + s
            for s in sides
            for k in ("thigh", "shin", "foot", "upper", "fore", "wrist")
        ]
        return dict(
            **{k: points[:, i] for i, k in enumerate(names)},
            tool=mid,
            tip=mid + delta,
            butt=mid - delta,
        )

    corrected = solve_tracks(
        corrected,
        lambda x: tracks(evaluate(x)),
        t,
        goals,
        np.array([0.06, 0.06, 0.04, 0.18, 0.1, 0.1, 0.05, 0.07, 0.18, 0.18, 0.1]),
    )
    from .stance import balance_fk, contact_hull

    soles = []
    for j, c in enumerate(legs):
        ids = (p[:, 2] < 0.009) & (p[:, 0] * (1 - 2 * j) > 0)
        patch = contact_hull(p[ids, :2] - c[2, :2])
        soles.append(
            feet[:, j, None, :2] + patch @ feetR[:, j, :2, :2].transpose(0, 2, 1)
        )
    contacts = [
        np.vstack([soles[j][i] for j in range(2) if lifts[i, j] < 0.001])
        for i in range(len(t))
    ]

    def shifted(delta):
        trial = corrected.copy()
        trial[:, :2] += delta
        return (
            evaluate(trial),
            masses,
            np.r_[1, 1, 1, [0.76, 0.24, 0, 1, 1, 1] * 2, 1, 1],
        )

    adjustment, history = balance_fk(shifted, contacts, 24, passes=5, margin=0.009)
    corrected[:, :2] += adjustment
    if goals:
        # Reconcile after support projection without letting the root slide again.
        for _ in range(2):
            if all(g["met"] for g in explain(tracks(evaluate(corrected)), t, goals)):
                break
            corrected = solve_tracks(
                corrected,
                lambda x: tracks(evaluate(x)),
                t,
                goals,
                np.array(
                    [
                        0.003,
                        0.003,
                        0.015,
                        0.06,
                        0.06,
                        0.06,
                        0.045,
                        0.05,
                        0.09,
                        0.085,
                        0.02,
                    ]
                ),
                iterations=6,
            )
            adjustment, history = balance_fk(
                shifted, contacts, 24, passes=4, margin=0.008
            )
            corrected[:, :2] += adjustment
    if tip_event is not None:
        # Preserve rigid spacing, project both wrist constraints, then rebalance.
        for _ in range(5):
            _, _, _, center, G, _ = evaluate(corrected, True)
            offset = target - center[key] - side * G[key, :, 0] * length / 2
            if np.linalg.norm(offset) < 0.003:
                break
            if world_path is None:
                # Split residual between attitude and grip translation. A pure
                # translation can saturate reach on one arm.
                direction = side * (target - center[key])
                yaw = np.arctan2(direction[1], direction[0])
                pitch = np.arctan2(direction[2], np.linalg.norm(direction[:2]))
                difference = np.array([yaw, pitch]) - corrected[key, 8:10]
                if orbit is not None:
                    difference[0] -= corrected[key, 3] + angles[key, 0]
                delta = np.clip(
                    np.arctan2(np.sin(difference), np.cos(difference)), -0.14, 0.14
                )
                corrected[:, 8:10] += window[:, None] * delta * 0.78
                _, _, _, center, G, _ = evaluate(corrected, True)
                offset = target - center[key] - side * G[key, :, 0] * length / 2
            correction += window[:, None] * offset
            adjustment, history = balance_fk(
                shifted, contacts, 24, passes=4, margin=0.008
            )
            corrected[:, :2] += adjustment
    points, R, move, center, G, err = evaluate(corrected, True)
    _, _, force, cop = _dynamics(points, masses, 24, allow_flight=True)
    extra = {}
    if windows is not None:
        for j, s in enumerate(sides):
            mask = p[:, 0] * (1 - 2 * j) > 0
            extra["grip" + s] = (hands["rest"] - p) * mask[:, None]
            extra["close" + s] = close[:, j]
            extra["curl" + s] = close[:, j] + 0.44 * rest[:, j] * (1 - close[:, j])
    if goals:
        import json

        extra["goal_report"] = json.dumps(explain(tracks(points), t, goals))
    return dict(
        **extra,
        **local_keys(b, R),
        move=move,
        region=region,
        soft=soft,
        lag=lag(move[:, 2], fps=24) - move[:, 2],
        grip=hands["rest"] - p,
        close=np.ones(len(t)),
        tool=center,
        mass_points=points,
        grip_positions=grips,
        support_mask=lifts < 0.001,
        path_error=np.linalg.norm(center - path_pos, axis=1)
        if world_path is not None
        else np.zeros(len(t)),
        orientation=Rotation.from_matrix(G).as_quat()[:, [3, 0, 1, 2]],
        axis=G[:, :, 0],
        residual=err,
        force=force,
        cop=cop,
        reference=q,
        solved=corrected,
        margin=history[-1][0],
        initial_margin=history[0][0],
        feet=feet,
        body_mass=body,
        length=length,
        mass=mass,
    )
