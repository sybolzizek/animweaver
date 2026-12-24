"""Sparse stage events to balanced full-body reference tracks in metres."""

import numpy as np
from .action_score import allocate
from .preview_control import sample_path, predict
from .paired_motion import plant_height


def clock(events, fps=24):
    durations = np.asarray(list(events.values()))
    t = allocate([(0, x) for x in durations], sum(durations), fps)
    return dict(zip(events, t[1:])), np.arange(round(t[-1] * fps) + 1) / fps


def step_track(t, initial, steps):
    p = np.tile(np.array(initial, float), (len(t), 1))
    airborne = np.zeros(len(t))
    for start, end, goal, clearance in steps:
        if not end > start:
            raise ValueError("Nonpositive swing duration")
        u = np.clip((t - start) / (end - start), 0, 1)
        p += (u * u * (3 - 2 * u))[:, None] * (np.array(goal) - p[-1])
        swing = 16 * u * u * (1 - u) ** 2
        p[:, 2] += clearance * swing
        airborne += swing
    return p, airborne


def track(t, keys):
    return sample_path([x[0] for x in keys], [x[1:] for x in keys], t)


def balance(reference, ankles, air, hip_offsets, lengths, arms, *, fps=24):
    # q = pelvis xyz, torso forward & lateral offset in world axes.
    support = (ankles[:, :, :2] * (1 - air[:, :, None])).sum(1) / np.maximum(
        (1 - air).sum(1)[:, None], 0.01
    )

    def model(q):
        hips = q[:, :3]
        upper = hips + np.c_[q[:, 3:], np.full(len(q), 0.47)]
        knees = (hips[:, None, :] + hip_offsets + ankles) / 2
        wrists = upper[:, None, :] + arms
        return np.stack(
            [
                hips,
                upper,
                upper + [0, 0, 0.21],
                *knees.transpose(1, 0, 2),
                *ankles.transpose(1, 0, 2),
                *wrists.transpose(1, 0, 2),
            ],
            axis=1,
        )

    solved = predict(
        reference,
        model,
        [24, 30, 8, 11, 11, 3, 3, 5, 5],
        support,
        [0.038, 0.038, 0.021, 0.033, 0.033],
        fps=fps,
        horizon=14,
    )
    for i, row in enumerate(solved):
        row[2] = plant_height(row[:3], hip_offsets[i], ankles[i], lengths)
    return solved


def redirect(
    t, tracks, key, steps, turns, levels, gestures, *, hip_width, leg_length, fps=24
):
    """Reproject a performance onto revised footfalls, turns and torso accents.

    Time keys share units. Rotation keys are absolute yaw angles in degrees.
    Footfall targets include landing yaw and keep planted intervals stationary.
    """
    from scipy.spatial.transform import Rotation

    def rot(yaw, pitch=0, bank=0):
        return Rotation.from_euler(
            "ZXY", np.stack(np.broadcast_arrays(yaw, pitch, bank), -1), degrees=True
        ).as_matrix()

    feet = []
    air = []
    angles = []
    for initial, heading, events in steps:
        times = [t[0]]
        values = [heading]
        for a, b, p, h, z in events:
            if a < times[-1] or b <= a:
                raise ValueError("Overlapping swing")
            if a > times[-1]:
                times.append(a)
                values.append(values[-1])
            times.append(b)
            values.append(z)
        x, w = step_track(t, initial, [(a, b, p, h) for a, b, p, h, _ in events])
        feet.append(x)
        air.append(w)
        angles.append(
            sample_path(times, values, t) if events else np.full(len(t), heading)
        )
    feet = np.stack(feet, 1)
    air = np.stack(air, 1)
    body, thorax, look, pitch, bank = track(t, turns).T
    pelvis = rot(body)
    hands = tracks[key + "hands"].copy()
    for j, events in gestures.items():
        hands[:, j] += track(t, events)
    torso = rot(thorax)
    hips = (
        pelvis[:, :, 0][:, None, :] * np.array([1, -1])[None, :, None] * hip_width * 0.5
    )
    plan = track(t, levels)
    q = balance(
        plan,
        feet,
        air,
        hips,
        [leg_length] * 2,
        np.einsum("nij,nkj->nki", torso, hands),
        fps=fps,
    )
    tilt = rot(
        0, np.degrees(np.arctan2(-q[:, 4], 0.46)), np.degrees(np.arctan2(q[:, 3], 0.46))
    )
    for name, v in dict(
        root=q[:, :3],
        feet=feet,
        pelvis=pelvis,
        chest=tilt @ torso,
        head=rot(look, pitch, bank),
        hands=hands,
        air=air,
        heading=np.stack(angles, 1),
    ).items():
        tracks[key + name] = v
