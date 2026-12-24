"""Stateless, seekable RGB finishing for a projected strike timeline.

All elapsed times are seconds. A hit's location is top-left normalized screen
space. Inputs stay in display RGB, so run after the renderer's view transform.
"""

from functools import lru_cache
from math import exp, pi

import cv2 as cv
import numpy as np


def ramp(a, b, t):
    u = max(0.0, min(1.0, (t - a) / (b - a)))
    return u * u * (3.0 - 2.0 * u)


@lru_cache(maxsize=2)
def _view(h, w):
    x, y = np.meshgrid(
        np.linspace(-1, 1, w, dtype=np.float32), np.linspace(-1, 1, h, dtype=np.float32)
    )
    return np.minimum(1, (x * x + y * y) * 0.57), (x + 1) * 0.5, (y + 1) * 0.5


def _soft(image, width):
    h, w = image.shape[:2]
    small = cv.resize(
        image, (max(1, w // 4), max(1, h // 4)), interpolation=cv.INTER_AREA
    )
    return cv.resize(cv.GaussianBlur(small, (0, 0), max(0.6, width * h / 4)), (w, h))


def zoom_exposure(frame, travel, *, center=(0.5, 0.5), mix=0.85, samples=23):
    """Integrate a radial shutter in picture space before adding sharp type.

    Travel is a fractional push along the optical axis. No neighbouring
    temporal samples are used, so the streaks cannot leak across a cut.
    """
    if not (0 <= mix <= 1 and 0 <= travel < 1 and samples >= 2):
        raise ValueError("Invalid zoom exposure")
    if not travel or not mix:
        return frame
    h, w = frame.shape[:2]
    origin = np.array(center, dtype=float) * [w - 1, h - 1]
    result = np.zeros_like(frame, dtype=np.float32)
    span = np.linspace(0, travel, samples)
    weights = np.hanning(2 * samples)[samples - 1 : -1]
    for delta, weight in zip(span, weights / weights.sum()):
        mat = cv.getRotationMatrix2D(tuple(origin), 0.0, 1.0 - delta)
        part = cv.warpAffine(
            frame,
            mat,
            (w, h),
            flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
            borderMode=cv.BORDER_REPLICATE,
        )
        result += weight.astype(np.float32) * part
    return result * mix + frame * (1.0 - mix)


def split_tone(rgb, *, amount=1.0, mono=0.0, paper=0.0):
    """Warm highlight rolloff, cool toe, and an optional ink-on-paper finish."""
    h, w = rgb.shape[:2]
    radius, _, _ = _view(h, w)
    levels = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    tone = levels + amount * 0.52 * (levels - 0.5) * levels * (1.0 - levels)
    warm = (levels * (1.0 - levels) * amount)[:, None] * np.array(
        [0.23, 0.06, -0.17], np.float32
    )
    cold = ((1.0 - levels) ** 5 * amount)[:, None] * np.array(
        [0.006, 0.012, 0.038], np.float32
    )
    lut = np.clip((tone[:, None] + warm + cold) * 255, 0, 255).astype(np.uint8)
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    base = cv.addWeighted(rgb, 1 - mono, cv.cvtColor(gray, cv.COLOR_GRAY2RGB), mono, 0)
    base = cv.LUT(base, lut.reshape(1, 256, 3))
    halo = _soft(cv.subtract(base, (154, 150, 140, 0)), 0.019)
    out = cv.addWeighted(base, 1.0, halo, 0.26 * amount, 0, dtype=cv.CV_32F)
    out *= (1.0 - (0.04 + 0.22 * amount) * radius**2)[:, :, None]
    if paper > 0:
        # Compress the midtones toward paper white but keep the contact and hair dark.
        wash = np.interp(
            np.arange(256), [0, 26, 74, 165, 255], [13, 40, 148, 220, 248]
        ).astype("uint8")
        ink = cv.LUT(gray, wash)
        lifted = ink.astype(np.float32)[:, :, None] * np.array(
            [1.0, 0.966, 0.9], np.float32
        )
        out = cv.addWeighted(out, 1.0 - paper, lifted, paper, 0)
    return out


@lru_cache(maxsize=32)
def _cloud(seed):
    return np.random.default_rng(seed).random((168, 7), dtype=np.float32).T


def embers(frame, seconds, *, energy, seed=0):
    """Low-density floating embers. Positions depend only on seed and time."""
    if energy <= 0:
        return
    h, w = frame.shape[:2]
    x, y, speed, depth, phase, rate, opacity = _cloud(seed)
    t = seconds
    u = (
        (x + 0.031 * t * (0.3 + speed) + 0.017 * np.sin(t * 0.84 + phase * 6.28)) % 1
    ) * w
    v = ((y - t * (0.019 + 0.07 * depth**2)) % 1) * h
    alpha = (
        opacity**2
        * (0.5 + 0.5 * np.sin(t * (1 + rate * 3) + phase * 6.28)) ** 2
        * energy
    )
    plate = np.zeros((h, w), np.uint8)
    for i in np.flatnonzero(alpha > 0.045):
        dx = round((1 + speed[i] * 1.8) * h / 540)
        dy = round((1 + depth[i] * 3.3) * h / 540)
        p = (round(u[i]), round(v[i]))
        cv.line(
            plate,
            p,
            (p[0] + dx, p[1] - dy),
            int(193 * alpha[i]),
            max(1, round(depth[i] ** 3 * h / 280)),
            cv.LINE_AA,
        )
    heat = cv.addWeighted(plate, 1.0, _soft(plate, 0.005), 1.6, 0, dtype=cv.CV_32F)
    frame += heat[:, :, None] * np.array([1.0, 0.64, 0.27], np.float32)


def strike(frame, age, x, y, *, strength, seed, angle=0.0):
    """Directed fluid splash with ballistic flecks, bloom and a brief radial punch.

    Angle is clockwise from screen right in radians. The effect does not require
    access to future frames or a previous render cache.
    """
    if not 0 <= age < 0.32 or strength <= 0:
        return frame
    h, w = frame.shape[:2]
    strength = min(2.0, strength)
    pulse = strength * exp(-age / 0.044)
    cx, cy = x * w, y * h
    if pulse > 0.02:

        def dolly(zoom):
            return cv.warpAffine(
                frame,
                cv.getRotationMatrix2D((cx, cy), 0, 1 + zoom * pulse),
                (w, h),
                borderMode=cv.BORDER_REPLICATE,
            )

        frame = cv.addWeighted(dolly(0.014), 0.79, dolly(0.046), 0.21, 0)
        _, u, v = _view(h, w)
        flash = np.exp(-(((u - x) * w / h) ** 2 + (v - y) ** 2) * 12.0)
        frame += (
            pulse
            * (8.0 + flash * 66.0)[:, :, None]
            * np.array([1.0, 0.82, 0.57], np.float32)
        )

    spread, turn, velocity, length, radius, duration, glow = _cloud(seed)
    theta = angle + (spread - 0.5) * 1.33
    theta = np.where(turn < 0.34, angle + spread * 2 * pi, theta)
    theta = np.where(turn > 0.87, theta + pi, theta)
    life = age / (0.085 + duration * 0.227)
    envelope = np.maximum(0.0, 1.0 - life) ** 1.6
    scale = min(1.55, strength**0.65)
    distance = (
        (0.026 + velocity**1.8 * 0.77) * h * scale * (1.0 - exp(-(age + 0.026) * 8.7))
    )
    ray = (0.007 + length**4 * 0.23) * h * scale * envelope
    half = (0.0013 + 0.006 * radius**5) * h * scale * envelope
    vec = np.column_stack((np.cos(theta), np.sin(theta)))
    tip = vec * distance[:, None] + np.float32([cx, cy])
    tip[:, 1] += age * age * h * (0.7 + velocity)
    base = tip - vec * np.minimum(ray, distance * 0.85)[:, None]
    edge = vec[:, ::-1] * np.float32([-1, 1]) * half[:, None]
    polys = np.rint(np.stack([tip, base + edge, base - edge], axis=1)).astype(np.int32)
    mask = np.zeros((h, w), np.uint8)
    energy = 175.0 * scale * envelope * (0.22 + 0.78 * glow)
    for i in np.flatnonzero(energy > 5.0):
        cv.fillConvexPoly(mask, polys[i], int(energy[i]), lineType=cv.LINE_AA)
    field = cv.addWeighted(mask, 0.98, _soft(mask, 0.011), 1.55, 0.0, dtype=cv.CV_32F)
    frame += field[:, :, None] * np.array([1.46, 0.93, 0.41], np.float32)
    return frame


def stamp(frame, matte, *, width, height, bottom, opacity):
    """Press a calligraphy alpha into a scene with a hard offset ink shadow."""
    h, w = frame.shape[:2]
    sw, sh = max(1, round(width * w)), max(1, round(height * h))
    alpha = cv.resize(matte, (sw, sh), interpolation=cv.INTER_AREA)
    top, left = round(bottom * h) - sh, (w - sw) // 2
    for dx, dy, color in [
        (round(0.006 * w), round(0.018 * h), [10.0, 6.0, 10.0]),
        (0, 0, [255.0, 250.0, 237.0]),
    ]:
        x, y = left + dx, top + dy
        crop = frame[max(y, 0) : min(y + sh, h), max(x, 0) : min(x + sw, w)]
        if not crop.size:
            continue
        a = alpha[
            max(-y, 0) : max(-y, 0) + crop.shape[0],
            max(-x, 0) : max(-x, 0) + crop.shape[1],
            None,
        ].astype(np.float32) * (opacity / 255.0)
        crop += (np.array(color, np.float32) - crop) * a


def shard_wipe(frame, progress):
    """Slide opposed planes of red lacquer past the lens with a beveled edge."""
    if not 0 < progress < 1:
        return
    h, w = frame.shape[:2]
    _, x, y = _view(h, w)
    t = progress * 2.0 - 1.0
    # Each cut is a signed distance in a tilted coordinate system. A second,
    # shallower cut below the lip gives the colored facets visible thickness.
    fill = np.zeros((h, w), np.uint8)
    red = np.array([202.0, 54.0, 27.0], np.float32)
    gold = np.array([164.0, 116.0, 70.0], np.float32)
    for i in range(4):
        u = x if i % 2 else 1 - x
        v = 1 - y if i > 1 else y
        phase = u * 1.85 + v * 0.78 + 0.37 * i + t * 0.49
        fold = np.abs(phase - np.rint(phase))
        z = v + 0.49 * fold + 0.42 * u
        edge = 1.18 - abs(t + 0.045 * (i - 1.5)) * 1.79 - z
        bevel = np.exp(-np.abs(edge) * 110)
        ink = 0.50 + 0.30 * fold + 0.21 * u + 0.16 * v + 0.08 * (i % 2)
        glint = 0.17 * np.exp(-np.abs(edge) * 16) + bevel
        shade = np.where(edge < 0, 0.21 + 0.34 * bevel, ink)
        plane = shade[:, :, None] * red + glint[:, :, None] * gold
        visible = edge > -0.047
        # Shadows are restricted to facets behind the cut, never into the shot.
        frame[(fill > 0) & (edge > -0.095) & ~visible] *= 0.59
        np.copyto(frame, plane, where=visible[:, :, None])
        fill[visible] = 1


@lru_cache(maxsize=4)
def _pigment(seed):
    """Seamless multi-octave value noise for the soft back layer."""
    rng = np.random.default_rng(seed)
    height = 512
    band = np.zeros((height, height), np.float32)
    for octave in range(6):
        n = 4 << octave
        knots = rng.standard_normal((n, n), dtype=np.float32)
        period = height // n
        row = np.arange(height, dtype="f") / period
        u, v = np.meshgrid(row, row)
        band += cv.remap(knots, u, v, cv.INTER_CUBIC, borderMode=cv.BORDER_WRAP) * (
            0.61**octave
        )
    return band / max(0.01, band.std())


def soft_holdout(samples):
    """Turn a sample cloud into an atmospheric matte, not an edge key."""
    if samples.ndim != 2 or samples.dtype != np.uint8:
        raise ValueError("Expected 8-bit, single-channel coverage")
    radius = max(1, round(samples.shape[0] / 55))
    brush = cv.getStructuringElement(cv.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
    close = cv.morphologyEx(samples, cv.MORPH_CLOSE, brush)
    return (
        cv.GaussianBlur(
            cv.dilate(close, np.ones((3, 3), "uint8")), (0, 0), radius * 0.79
        ).astype("f")
        / 255
    )


def smoke_plate(rgb, samples, seconds, *, density=1.0, light=0.0, seed=0):
    """Animate an occluded cloud of pigment between the action and the set.

    density fades back to the unmodified room. light fades the ground wash
    from dark umber to a high-key ivory. Samples are binary actor coverage.
    """
    if density <= 0:
        return rgb
    if not 0 <= density <= 1 or not 0 <= light <= 1:
        raise ValueError("Density and light must be in [0,1]")
    h, w = rgb.shape[:2]
    radius, u, v = _view(*samples.shape)
    noise = _pigment(seed)
    t = float(seconds)

    def sample(x, y):
        return cv.remap(
            noise,
            x.astype("f"),
            y.astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_WRAP,
        )

    x = 306 * u + 47 * v + 20 * t
    y = 184 * v - 20 * u + 12 * t
    curl = sample(x * 1.47 - 31 * t, y * 1.6 + 20 * t)
    shade = sample(x + 16 * curl, y - 17 * curl)
    texture = sample(2.65 * x - 32 * t, 2.65 * y + 19 * shade)
    wash = 0.55 + 0.27 * shade + 0.08 * texture + 0.36 * v - 0.62 * radius
    dark = np.clip(wash, 0, 1.6)[..., None] * np.array([47, 33, 25], "f") + [
        13.0,
        11.0,
        14.0,
    ]
    pale = np.clip(0.8 + 0.27 * wash, 0, 1.03)[..., None] * np.array(
        [229, 224, 213], "f"
    )
    ink = (1 - light) * dark + light * pale
    bg = cv.resize(np.float32(ink), (w, h), interpolation=cv.INTER_CUBIC)
    matte = cv.resize(soft_holdout(samples), (w, h))
    # Use the actual radiance discontinuities to keep thin backlit hair.
    # The sparse pass alone leaves a strip of the original room at silhouettes.
    filt = getattr(getattr(cv, "ximgproc", None), "guidedFilter", None)
    if filt is not None:
        matte = filt(rgb, matte, max(2, round(h / 38)), 32.0)
    matte = np.clip((matte - 0.32) * 2.65, 0.0, 1.0)
    matte = matte * matte * (3.0 - 2.0 * matte)
    alpha = (1 - matte)[..., None] * density
    return np.clip(rgb + (bg - rgb) * alpha, 0, 255).astype("uint8")
