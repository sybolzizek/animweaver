"""Shot-local brush passes. Coordinates are projected normalized screen units.
Use RGB display values, after exposure integration and before the edit wipe.
"""

from functools import lru_cache
import numpy as np
import cv2 as cv
from .impact_finish import _soft, _cloud, ramp, strike, _view, _pigment


def _crop_field(a, h, w):
    return cv.resize(a, (w, h), interpolation=cv.INTER_LINEAR)


def floor_burst(rgb, hit, age):
    """Ground-hugging grit with short horizontal skips and a suspended dust plume."""
    if not 0 <= age <= 0.6:
        return
    h, w = rgb.shape[:2]
    u, v, age = float(hit["x"]), float(hit["y"]), float(age)
    q = hit["strength"] * (1 - age / 0.6) ** 1.7
    t = age + 0.024
    a, b, c, d, e, g, j = _cloud(int(hit["frame"]))
    x = u * w + np.sign(a - 0.5) * (0.18 + 1.85 * d) * t * h
    y = v * h - (np.maximum(0, t * b * 1.48 - 4 * t * t) + 0.15 * t * (c - 0.5)) * h
    particles = np.zeros((h, w), np.uint8)
    for k in range(len(x)):
        cv.ellipse(
            particles,
            (round(x[k]), round(y[k])),
            (max(1, round(e[k] ** 3 * 0.016 * h)), max(1, round(0.004 * h * g[k]))),
            0,
            0,
            360,
            int(24 + 124 * j[k]),
            -1,
            cv.LINE_AA,
        )
    halo = _soft(particles, 0.022)
    rgb += (
        np.float32(particles[..., None]) * q * 0.82
        + halo[..., None] * np.array([2.4, 2.1, 1.85], np.float32) * q
    )
    _, xx, yy = _view(h // 3, w // 3)
    smoke = np.exp(
        -(
            ((xx - u) * (w / h) / (0.09 + 0.91 * t)) ** 2
            + ((yy - v + 0.36 * t) / (0.036 + 0.34 * t)) ** 2
        )
        * 1.6
    )
    n = cv.remap(
        _pigment(int(hit["frame"])),
        xx * 725,
        yy * 1010 + t * 210,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_WRAP,
    )
    rgb += (
        _crop_field(np.maximum(smoke * (0.64 + 0.23 * n), 0), h, w)[..., None]
        * q
        * np.float32([152, 132, 109])
    )


@lru_cache(maxsize=24)
def _bristles(seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(size=(50, 7)).astype(np.float32), rng.normal(
        0, 1, (50, 17)
    ).astype(np.float32)


def impact_trail(frame, hit, age, *, exposure=1.0, ink=False):
    """A travelling wedge of distorted ink and airborne grains, referenced to the contact.
    Only a short interval after the strike carries hot colour. Its imprint may be held.
    """
    age, exposure = float(age), float(exposure)
    if hit["striker"] == "floor":
        floor_burst(frame, hit, age)
        return frame
    if age < 0 or age > 0.36:
        return frame
    h, w = frame.shape[:2]
    force = hit["strength"] * (0.86 + 0.22 * np.tanh(hit.get("impulse", 0.0) / 28.0))
    seed = int(hit["frame"]) * 239
    angle = float(hit["angle"])
    power = (1 - ramp(0.022, 0.32, age)) * force
    x, y = float(hit["x"]), float(hit["y"])
    start = np.float32([w * x, h * y])
    plane = np.zeros((h, w), np.uint8)
    specks, drift = _bristles(seed)
    u = np.linspace(0, 1, 17, dtype=np.float32)
    t = max(0, age - 0.015)
    extent = (0.16 + 0.88 * (1 - np.exp(-age * 12))) * force
    for i, (rad, fraction, r, spread, flip, opacity, bend) in enumerate(specks):
        th = angle + (rad - 0.5) * 1.01
        if flip < 0.22:
            th += np.pi
        if flip > 0.87:
            th += 2.7 * (r - 0.5)
        axis = np.float32([np.cos(th), np.sin(th)])
        perp = np.float32([-axis[1], axis[0]])
        size = extent * (0.34 + 0.85 * fraction * fraction) * h
        root = (0.23 * spread - 0.12) * min(0.8, force)
        width = (1 - u) ** 1.65 * h * (0.001 + 0.054 * r**4) * force
        width *= np.clip(1+drift[i]*.25,.03,1.5)
        pts = (
            start
            + (u + min(0.74, t * 2.55))[:, None] * size * axis
            + ((root + 0.26 * u**2 * (bend - 0.5) + 0.0023 * drift[i]) * h)[:, None]
            * perp
        )
        offsets = width[:, None] * perp
        poly = np.vstack((pts + offsets, (pts - offsets)[::-1]))
        cv.fillPoly(
            plane, [np.rint(poly).astype(np.int32)], int(50 + 172 * opacity), cv.LINE_AA
        )
    tint = np.float32([1.0, 0.94, 0.86] if ink else [1.0, 0.64, 0.29])
    light = _soft(plane, 0.036)
    frame += (plane.astype("f") * 0.48 + light * 0.75)[..., None] * tint * power
    # Only keep fine, physical spark streaks for the first third of the burst.
    if age < 0.11:
        frame = strike(frame, age, x, y, strength=force * 0.65, seed=seed, angle=angle)
    _, xx, yy = _view(h // 3, w // 3)
    dx = (xx - x) * w / h
    dy = yy - y
    u = dx * np.cos(angle) + dy * np.sin(angle)
    v = -dx * np.sin(angle) + dy * np.cos(angle)
    n = cv.remap(
        _pigment(seed % 3),
        xx * 367 - t * 125,
        yy * 274,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_WRAP,
    )
    radius = 0.03 + 0.17 * min(1, age / 0.13)
    core = np.exp(
        -((u - 0.10) ** 2 / (radius * 3 + 0.14) ** 2 + (v + 0.018 * n) ** 2 / radius**2)
    )
    pulse = (np.maximum(0.1, 1 + 0.24 * n) * core) * power * (0.68 + 0.5 * exposure)
    frame += _crop_field(pulse, h, w)[..., None] * tint * 138
    return frame


def orbit_brush(frame, matte, centre, phase, power, seed=21):
    """Broken elliptic strokes in the space behind an animated subject."""
    if power <= 0:
        return
    h, w = frame.shape[:2]
    path = np.zeros((h, w), np.uint8)
    spec, noise = _bristles(seed)
    u = np.linspace(0, 1, 65, dtype=np.float32)
    for i, (r, g, d, fraction, j, b, v) in enumerate(spec):
        a = phase * 2 * np.pi + (r - 0.5) * 1.5 + (0.55 + d) * u * 2.6 + (i % 2) * np.pi
        hgt = 0.48 + g * 0.24 + 0.18 * u
        pos = np.stack(
            [
                w * centre[0] + h * hgt * np.cos(a),
                h * centre[1] + h * hgt * 0.56 * np.sin(a),
            ],
            axis=1,
        )
        normal = np.stack([np.cos(a), np.sin(a)], axis=1)
        wiggle = np.interp(u, np.linspace(0, 1, 17), noise[i])
        width = h * np.maximum(
            0, 0.001 + 0.022 * (b**4) * np.sin(np.pi * u) ** 2 + 0.001 * wiggle
        )
        offset = normal * width[:, None]
        cv.fillPoly(
            path,
            [np.rint(np.vstack((pos + offset, (pos - offset)[::-1]))).astype(np.int32)],
            int(60 + 185 * j),
            cv.LINE_AA,
        )
    field = (path.astype("f") + 0.9 * _soft(path, 0.015)) * power
    behind = 1 - cv.resize(matte, (w, h)) * 0.96
    frame += field[..., None] * behind[..., None] * np.float32([1.16, 0.49, 0.105])


