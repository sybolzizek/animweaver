"""One-axis linked effective masses. Distances in metres, time in seconds."""

import numpy as np
from scipy.signal import find_peaks


def transfer(
    mass,
    travel,
    *,
    energy,
    tempo=1.0,
    count=1,
    withdraw=False,
    frames=72,
    fps=24,
    pad_mass=4.0,
    substeps=20,
):
    if (
        not np.isfinite([mass, travel, energy, tempo, pad_mass, fps]).all()
        or min(mass, travel, energy, tempo, pad_mass, fps, substeps) <= 0
        or count not in (1, 2)
    ):
        raise ValueError("Invalid impulse task")
    # Translate available energy to a timing scale, not an imposed collision impulse.
    m = mass * np.array([0.22, 0.145, 0.042, 0.019])
    speed = np.sqrt(2 * energy / (m[-1] + 0.35 * m[-2]))
    power = energy / (energy + 10.0)
    attack = np.clip(1.45 * travel / speed, 0.155, 0.56) / tempo
    wind = (0.16 + 0.31 * power) / tempo
    retreat = (0.25 + 0.14 * power) / tempo
    step = 0.48 * np.sqrt(mass / 60) ** 0.22
    start = step + 0.13 + wind
    interval = attack + retreat * 0.88 + 0.055
    ends = start + (count - 1) * interval + attack
    if ends + retreat + 0.28 > (frames - 1) / fps:
        raise ValueError("Insufficient recovery time")
    dt = 1 / (fps * substeps)
    t = np.arange(frames * substeps) * dt

    def ease(u):
        u = np.clip(u, 0, 1)
        return u * u * (3 - 2 * u)

    # Muscle drives shift the relative equilibria of consecutive segments.
    part = np.array([0.16, 0.22, 0.23, 0.39])
    delay = attack * np.array([0, 0.11, 0.19, 0.29])
    deflection = 0.014 + 0.095 * power
    cmd = np.zeros((len(t), 4))
    for i in range(count):
        u = t[:, None] - start - i * interval
        pull = wind if i == 0 else min(wind, interval * 0.32)
        back = ease((u + pull) / pull) * ease((delay + 0.015 - u) / pull)
        push = ease((u - delay) / (attack - delay * 0.48)) * ease(
            (attack + retreat + delay - u) / retreat
        )
        cmd += part * ((travel + deflection) * push - power * 0.16 * back)
    # Parent and child receive equal opposite joint forces.
    x = np.zeros(4)
    v = x.copy()
    k = m * np.array([53.0, 65.0, 82.0, 110.0]) ** 2
    damping = 1.56 * np.sqrt(m * k)
    dx = np.gradient(cmd, dt, axis=0)
    pad = pv = 0.0
    out = np.zeros((len(t), 12))
    for i in range(len(t)):
        force = k * (cmd[i] - np.diff(x, prepend=0)) + damping * (
            dx[i] - np.diff(v, prepend=0)
        )
        v += np.diff(-force, append=0) * dt / m
        pv += (-950 * pad - 45 * pv) * dt
        impulse = 0.0
        if not withdraw and x[3] + dt * v[3] > travel + pad + dt * pv and v[3] > pv:
            impulse = (v[3] - pv) / (1 / m[3] + 1 / pad_mass)
            v[3] -= impulse / m[3]
            pv += impulse / pad_mass
        x += dt * v
        pad += dt * pv
        out[i, :4] = x
        out[i, 4:8] = v
        out[i, 8:] = pad, impulse, force[0] * dt, pv
    peaks = find_peaks(out[:, 3], distance=int(0.25 / dt), height=0.65 * travel)[0]
    if len(peaks) != count:
        raise ValueError("Unresolved motion peaks")
    # All alternatives share the same sample clock.
    sample = np.arange(frames) * substeps
    return dict(
        distance=out[sample, :4],
        pad=out[sample, 8],
        impulse=np.diff(np.cumsum(out[:, 9])[sample], prepend=0.0),
        momentum=out[sample, 4:8] * m,
        events=peaks / substeps,
        attack=attack,
        wind=wind,
        retreat=retreat,
        start=start,
        interval=interval,
        step=step,
        energy=energy,
        power=power,
        travel=travel,
        withdraw=withdraw,
        body_mass=mass,
        fps=fps,
        base_impulse=np.diff(np.cumsum(out[:, 10])[sample], prepend=0.0),
        pad_velocity=out[sample, 11],
    )


def schedule(a, frames, peak):
    """Independent pelvis, spine, shoulder and end-effector clocks, one plant across repeats."""
    t = np.arange(frames) / a["fps"]
    last = a["start"] + (len(a["events"]) - 1) * a["interval"]
    stop = last + a["attack"] + a["retreat"]

    def ease(x):
        q = np.clip(x, 0, 1)
        return q * q * (3 - 2 * q)

    hold = ease((t - 0.045) / a["step"]) * ease((t - stop - 0.02) / (-a["step"]) + 1.0)
    phase = np.where(
        t < a["start"],
        (0.10 + 0.44 * hold) * peak,
        peak + (frames - 1 - peak) * (0.46 + 0.44 * (1 - hold)),
    )
    power = a["power"]
    load = ease((t - a["start"] + a["wind"]) / a["wind"]) * ease(
        (a["start"] + 0.08 - t) / 0.16
    )
    return (
        phase,
        load,
        a["distance"] / (a["travel"] * np.array([0.16, 0.38, 0.61, 1.0])),
        power,
    )
