"""Seekable painted combat passes. Scene-independent shot cues use seconds.
Work on display RGB after scene lighting but before typography and transitions.
The evidence tuple is the per-exposure row from combat_clock.observe.
"""

from math import sin, cos
from functools import lru_cache

import cv2 as cv
import numpy as np
from .impact_finish import _view, _pigment, _soft, soft_holdout, ramp, zoom_exposure


def _sat(x):
    return np.clip(x, 0.0, 1.0)


def _dye(a, color):
    return a[..., None] * np.asarray(color, dtype=np.float32)


def _noise(x, y, seed):
    return cv.remap(
        _pigment(seed),
        np.asarray(x, "f"),
        np.asarray(y, "f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_WRAP,
    )


def _shoulder(rgb, toe=172.0):
    # Preserve contrast below the shoulder and avoid clipped white boxes.
    span = 253.0 - toe
    bright = np.maximum(rgb - toe, 0.0)
    return np.maximum(0.0, np.minimum(rgb, toe) + span * bright / (span + bright))


def _mask(mask, raw):
    # Sparse triangle holdouts can drop fragments inside a large face.
    # Fill small bays before using the plate as an edge-aware upsampling guide.
    r = max(1, round(mask.shape[0] * 0.045))
    m = cv.morphologyEx(
        mask,
        cv.MORPH_CLOSE,
        cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)),
    )
    coverage = cv.resize(soft_holdout(m), raw.shape[:2][::-1])
    guide = getattr(getattr(cv, "ximgproc", None), "guidedFilter", None)
    if guide is not None:
        coverage = guide(raw, coverage, max(2, round(raw.shape[0] / 38)), 32.0)
    m = _sat((coverage - 0.36) * 3.25)
    return m * m * (3 - 2 * m)


@lru_cache(maxsize=8)
def _spray(seed):
    return np.random.default_rng(seed).random((8, 1080), dtype="f")


def _foil_dust(ink, m, cx, cy, t):
    """Specks of torn gold leaf with tangential travel and an elliptical orbit."""
    h, w = m.shape
    j, r, k, b, p, s, a, z = _spray(53)
    phase = 6.283 * j + (1.2 + k * 2.65) * t
    d = 0.25 + 0.84 * r**0.69 + 0.038 * np.sin(phase * 3)
    x = d * np.cos(phase)
    y = d * np.sin(phase) * 0.61 - 0.16 * x
    dust = np.zeros((h, w), "uint8")
    gains = (0.42 + 0.58 * np.cos(phase * 2.3 + s * 8) ** 2) * a
    inds = np.flatnonzero((gains > 0.17) & (abs(y) < 0.60))
    for i in inds:
        size = max(1, round(h * (0.0008 + 0.0033 * p[i] ** 4 + 0.0068 * z[i] ** 8)))
        cv.ellipse(
            dust,
            (int(w * cx + x[i] * h), int(h * (cy + y[i]))),
            (size, max(1, size // 2)),
            float(phase[i] * 57.3 + 90 + 35 * b[i]),
            0,
            360,
            int(gains[i] * 255),
            -1,
            cv.LINE_AA,
        )
    leaf = np.float32(dust) * (1 - 0.94 * m) / 255
    ink += _dye(leaf + 1.45 * _soft(leaf, 0.011), (360, 216, 54))


def _chips(shape, origin, angle, age, seed):
    # Cross-polarized splinters, spaced along the impact cone. The exact
    # clock can be frozen or eased for an ink hold without changing the seed.
    h, w = shape
    j, r, k, b, p, s, a, z = _spray(seed)
    theta = angle + (j - 0.5) * (1.85 + 1.15 * r)
    theta = np.where(k < 0.18, theta + np.pi, theta)
    t = age + 0.011
    travel = (0.025 + (1.4 + 4.7 * s) * t) * (r**0.46)
    bend = (t * t) * (0.52 + 0.89 * r)
    direction = np.column_stack((np.cos(theta), np.sin(theta)))
    tip = direction * travel[:, None] * h + np.float32([origin[0] * w, origin[1] * h])
    tip[:, 1] += bend * h
    side = direction[:, ::-1] * [1, -1]
    width = h * (0.00045 + 0.0024 * b**3 + 0.0031 * p**7)
    end = (
        tip
        - direction * ((0.0016 + 0.025 * p**6) * h)[:, None]
        + side * ((z - 0.5) * width)[:, None]
    )
    points = np.rint(
        np.stack(
            [tip, end + side * width[:, None], end - side * width[:, None]], axis=1
        )
    ).astype(np.int32)
    strength = 255 * _sat(1 - age / (0.13 + 0.62 * a)) * (0.14 + 0.86 * s)
    field = np.zeros(shape, "uint8")
    for idx in np.flatnonzero(strength > 9):
        cv.fillConvexPoly(field, points[idx], int(strength[idx]), cv.LINE_AA)
    return np.float32(field) / 255


def _lacquer(tone, raw, m, sec, white):
    """Advect two ridged foils in polar space; their erosion fields curl
    through the stroke to keep bright flecks connected to dark pigment."""
    h, w = m.shape
    vig, u, v = _view(h, w)
    y = cv.cvtColor(raw, cv.COLOR_RGB2GRAY)
    light = raw.astype("f")
    # Red mids, deep ink-blue shadows, and a shallow yellow photographic toe.
    body = light * 1.31 - y[..., None] * 0.31
    body = (body - 86) * 1.33 + 76
    body[..., 0] += 17
    body[..., 2] += 36 * _sat(1 - y.astype("f") / 78)
    under = tone * np.float32([0.62, 0.33, 0.51]) + np.float32([4.0, 1, 3])
    rim = _sat(2.6 * (_soft(m, 0.02) - m))
    ink = under + (body - under) * m[..., None] + _dye(rim, (53, 22, 88))
    # Smooth pursuit of the major silhouette, avoiding discontinuous bounding-box jumps.
    moments = cv.moments(m)
    cx = 0.27 + 0.46 * moments["m10"] / max(moments["m00"], 1) / w
    cy = 0.35 + 0.30 * moments["m01"] / max(moments["m00"], 1) / h
    # Ease to a drifting hold with the subject and resume on the exit.
    t = sec - 0.87 * max(0.0, min(0.33, sec - 0.73))
    x = (u - cx) * (w / h)
    yy = (v - cy) + 0.16 * x
    d = cv.magnitude(x, yy * 1.66)
    theta = cv.phase(x, yy * 1.66)
    field = _noise(x * 210 + 50 * t, yy * 410 + 74 * t, 921)
    arc = theta - 3.8 * t + 0.36 * d + 0.08 * field
    thick = 0.065 + 0.06 * np.cos(arc * 2) + 0.028 * field
    radius = (
        d
        - 0.706
        - 0.125 * np.sin(arc * 2.0)
        - 0.058 * np.sin(arc * 5 + 0.74)
        - 0.026 * field
    )
    warp = _noise(np.cos(arc) * 185 + 109 * t, np.sin(arc) * 190 + 57 * field, 37)
    stroke = radius + 0.03 * warp
    gate = _sat((0.205 + thick - np.abs(stroke)) * 10) * _sat(1.18 + 0.38 * field)
    grain = _noise(
        278 * np.cos(arc) + 26 * warp, 2320 * stroke + 240 * np.sin(arc), 903
    )
    thin = _sat((0.33 - np.abs(grain + 0.24 * warp)) * 4.8)
    fleck = _sat((grain + 0.49 * warp - 1.45) * 2.6)
    base = (thin * 0.67 + fleck + 0.2 * _sat(grain + 0.56)) * gate
    # Foil trails behind the actor, with the lower crest passing in front.
    near = _sat(4.2 * (v - 0.63)) * _sat(10 * (d - 0.46))
    wet = base * (1 - m + 0.84 * near * m)
    bronze = wet * (_sat(0.77 + field * 0.38) + 0.13)
    ink *= (
        1 - 0.65 * _sat(gate * (1 - 0.85 * base) * (1 - m + 0.66 * near * m))[..., None]
    )
    ink += _dye(bronze, (242, 129, 24)) + _dye(_soft(wet, 0.015), (107, 32, 4))
    ink += _dye(fleck * wet, (125, 131, 65))
    # A thin blue rim follows the actual dark-light boundary, no channel shift on eyes.
    edge = _sat((_soft(y.astype("f"), 0.018) - y) / 66)
    ink += _dye(edge * m, (8, 17, 84))
    _foil_dust(ink, m, cx, cy, t)
    factor = ramp(0.00, 0.13, sec)
    ink += _dye(
        _sat((white - 0.09) * 3.4) * _soft(y.astype("f"), 0.037), (1.1, 0.58, 0.3)
    )
    ink *= 1 - 0.28 * vig[..., None]
    return tone + (ink - tone) * factor


def _pressure(tone, raw, m, red, paper):
    """Raise meso-scale contrast on face and fingers before adding impact white."""
    y = cv.cvtColor(raw, cv.COLOR_RGB2GRAY).astype("f")
    detail = y - _soft(y, 0.017)
    local = _soft(y, 0.009) - _soft(y, 0.064)
    luminance = (y - 112) * 1.23 + 103 + detail * 0.44 + local * 0.27
    body = luminance[..., None] + (raw.astype("f") - y[..., None]) * (
        0.35 - 0.19 * paper
    )
    vig, u, v = _view(*m.shape)
    body += _dye(_sat(1 - np.abs(y - 96) / 100), (6, -6, -7))
    body += _dye(_sat(1 - y / 68), (4, 1, 8))
    intensity = cv.cvtColor(tone.astype("f"), cv.COLOR_RGB2GRAY)
    field = _sat((intensity - 10) / 208)
    ground = _dye(field, (48 + 91 * red, 32 + 32 * red, 26 + 32 * red)) + np.float32(
        [17.0, 7.0, 12.0]
    )
    ground += _dye(field * field * paper, (78.0, 98.0, 87.0))
    color = ground + (body - ground) * m[..., None]
    color *= 1.0 - 0.26 * vig[..., None]
    return color


def _blow(color, hit, age, exposure, paper):
    """Layer a fractured, directional velocity fan on the near side of contact."""
    h, w = color.shape[:2]
    _, u, v = _view(h, w)
    direction = float(hit["angle"])
    px, py = hit["x"], hit["y"]
    seed = int(hit["frame"])
    x = (u - px) * (w / h)
    y = v - py
    cs, sn = cos(direction), sin(direction)
    q = x * cs + y * sn
    r = y * cs - x * sn
    noise = _noise(q * 305 - age * 227, r * 697, 31)
    tail = np.exp(-((q - 0.17) ** 2 * 2.3 + r * r * 12))
    radius = 0.070 + 0.024 * paper + 0.044 * exposure
    width = radius + 0.16 * _sat(q)
    reach = 0.16 + 1.11 * (1 - np.exp(-age * 14.0))
    axis = _sat((q + 0.19 + 0.025 * noise) * 7.5) * _sat(
        (reach - q + 0.073 * noise) * 6
    )
    t = r - 0.053 * q * q + 0.005 * noise
    dry = _noise(q * 211 - 422 * age, t * 2925 + 31 * noise, 54)
    fibre = _noise(q * 151 - 513 * age, t * 6512 + 34 * noise, 32)
    band = axis * _sat(1.28 - np.abs(t / width) + 0.24 * dry + 0.12 * fibre)
    wisps = (
        _sat((dry + 0.41 * fibre - 1.03) * 1.7)
        * _sat(1.35 - np.abs(t / (width * 1.32)))
        * axis
    )
    hot = np.exp(-((q - 0.03) ** 2 * 15 + np.square(r / (radius * 0.86))))
    chips = _chips((h, w), (px, py), direction, float(age), seed)
    pulse = 1 - ramp(0.11, 0.47, age)
    drift = 0.45 + 0.55 * pulse
    if hit.get("replay"):
        drift = 1 - ramp(0.075, 0.51, age)
    paint = band * 0.67 + wisps * 0.73
    color += _dye(tail * (0.48 + exposure * 0.58) * drift, (70, 53, 44))
    color += _dye(chips * drift, (315, 262, 185))
    color += _dye(hot * drift, (194, 156, 134))
    # Opaque white dry-brush marks have more body than a screen-add flare.
    color += (np.float32([254, 242, 222]) - color) * (_sat(paint * drift))[..., None]
    return color


def _split_brush(shape, center, angle, age, seed):
    """Outward-moving pools with separated brush hairs and an open centre.

    The pressure wave outruns the denser ink and splits it into two banks.
    Traverse in screen-height units so changing the gate preserves brush size.
    """
    h, w = shape
    _, u, v = _view(h, w)
    x, y = (u - center[0]) * (w / h), v - center[1]
    c, s = cos(angle), sin(angle)
    along = x * c + y * s
    cross = y * c - x * s
    # Phase follows the particles along the stroke. Keep their birth directions
    # constant on a suspended exposure and allow strips to peel away at the tip.
    distance = float(0.025 + 1.55 * (1.0 - np.exp(-9.0 * age)))
    forward = _sat(along)
    wave = _noise(366 * (along - distance * 0.6), 520 * cross, 427)
    offset = _noise(188 * (along - distance * 0.23) + 7 * wave, 920 * cross, 318)
    q = along + 0.018 * wave
    r = cross + 0.004 * offset + 0.007 * wave * forward
    dry = _noise(125 * (q - distance), r * 4200 + wave * 23, 491)
    bristles = _noise(q * 195 - 450 * distance, r * 8690 + 23 * dry, 312)
    flare = 0.36 + 0.64 * ramp(0.005, 0.155, age)
    dark = np.zeros_like(u)
    light = np.zeros_like(u)
    for i, (rise, bank, weight, speed, trim) in enumerate(_spray(seed)[:5, :8].T):
        sign = 1 if i % 2 else -1
        bend = sign * (0.04 + 0.26 * rise) * forward * flare
        arc = sign * (0.018 + 0.115 * bank) * forward**2
        centerline = (
            bend + arc + sign * (i // 2) * 0.013 + (0.003 + 0.009 * forward) * dry
        )
        radius = (0.008 + 0.015 * weight + 0.025 * forward) * (1.0 + 0.17 * offset)
        edge = _sat(
            1.0 - np.abs(r - centerline) / np.maximum(radius, 0.006) + 0.25 * bristles
        )
        head = distance * (0.55 + 0.63 * speed)
        tail = (0.04 + 0.51 * trim) * distance - 0.042
        sweep = _sat((head - q) * 12) * _sat((q - tail) * 12)
        patch = sweep * edge
        light = np.maximum(light, patch * (0.58 + 0.42 * weight))
        dark = np.maximum(
            dark, sweep * _sat(1.32 - np.abs(r - centerline * 1.22) / 0.043)
        )
    shock = _sat(
        1 - np.abs(q - distance * 0.43 + 0.62 * cross**2 + 0.008 * offset) / 0.011
    )
    light += shock * _sat(1 - np.abs(cross) / (0.03 + 0.33 * distance)) * 0.54
    # The wider eddies only reach the far side of the actor.
    ink = _sat((distance + 0.07 * offset - q) * 5) * _sat((q + 0.05) * 8)
    fan = _sat(1.25 - np.abs(r) / (0.045 + 0.24 * forward) + 0.13 * dry) * ink
    return light, dark, fan, along, cross


def _readable_contact(color, raw, matte, hit, age, exposure, paper, saturation):
    """Backlight the contact with ink and keep the struck surface readable."""
    replay = bool(hit.get("replay"))
    age = float(age)
    # In a counter-angle reprise the second reveal is the recovery, not
    # another full-strength hit. Colour returns as the monochrome plate clears.
    progress = ramp(0.03, 0.54, age) if replay else 0.0
    restore = progress * float(_sat((saturation - 36) / 74))
    pigment = raw.astype("f") - cv.cvtColor(raw, cv.COLOR_RGB2GRAY)[..., None]
    color += pigment * (0.72 * restore + 0.19 * (1.0 - paper)) * matte[..., None]
    focus = (float(hit["x"]), float(hit["y"]))
    angle = float(hit["angle"])
    h, w = matte.shape
    scale = min(1.0, 460.0 / h)
    size = (round(h * scale), max(1, round(w * scale)))
    seed = int(hit["frame"])
    strokes, underdraw, fan, q, r = (
        cv.resize(f, (w, h)) for f in _split_brush(size, focus, angle, age, seed)
    )
    grit = _chips(matte.shape, focus, angle, age, seed)
    peak = 1.0 - ramp(0.0, 0.090, age)
    sustain = (
        1.0 - ramp(0.21, 0.54, age)
        if replay
        else 0.68 + 0.32 * (1.0 - ramp(0.07, 0.20, age))
    )
    # Small changes to soft masks must not let streaks jump to the near side.
    protection = np.maximum(matte, _soft(matte, 0.012))
    far = (1.0 - protection) * sustain
    color *= 1.0 - (0.65 * far * underdraw)[..., None]
    color += _dye(far * fan, (178, 151, 121))
    color += _dye(far * strokes, (483, 472, 451))
    color += _dye(_soft((strokes * 0.87 + fan * 0.42) * far, 0.029), (86, 55, 39))
    # Avoid lifting blacks across the contact plane. Limit the near-side
    # stroke to fleeting, broken flecks and a narrow glint at the collision.
    open_lane = _sat((np.abs(r) - 0.028) / 0.052)
    flecks = (0.21 + 0.79 * open_lane) * sustain * matte
    color += _dye(flecks * strokes, (98, 85, 72))
    color += _dye(grit * (0.95 - 0.47 * matte) * sustain, (376, 325, 264))
    hot = np.exp(-((q / 0.071) ** 2 + (r / 0.037) ** 2))
    radiance = np.exp(-((q / 0.24) ** 2 + (r / 0.145) ** 2))
    color += _dye(hot * peak, (137, 109, 73))
    color += _dye(radiance * (peak + 0.25 * sustain), (64, 43, 27))
    # Backscatter tracing a turning limb, not a uniform glow over the skin.
    luma = cv.cvtColor(raw, cv.COLOR_RGB2GRAY).astype("f")
    sheen = _sat((luma - _soft(luma, 0.018)) / 61)
    energy = np.exp(-((q - 0.22) ** 2 * 2.5 + r * r * 10.5)) * sustain * matte
    color += _dye(energy * sheen, (89, 79, 69))
    color += _dye(energy * (0.44 + 0.60 * exposure), (31, 25, 18))
    # Flash the set, not the opponent's shoulder or the fist.
    pulse = (0.47 * peak + 0.59 * exposure) * sustain
    color += _dye((1.0 - 0.87 * protection) * pulse, (90, 79, 63))
    return color


def _bristles(shape, origin, angle, age, seed):
    """Tapered paths in bristle families, advected in the contact plane.

    The front of each track travels farther than the root. A few of the
    paths stay behind as the core dissipates. All widths use gate height.
    """
    h, w = shape
    j, r, k, b, p, s, a, z = _spray(seed)[:, :180]
    t = np.linspace(0, 1, 19, dtype="f")
    drift = 1 - np.exp(-float(age) * 6)
    # Splitting the brush into tufts leaves material gaps between the trails.
    group = np.arange(len(j)) // 15
    offset = (r[group] - 0.5) * 0.194 + (j - 0.5) * 0.031
    slope = (p[group] - 0.5) * 0.21 + (k - 0.5) * 0.13
    arc = (a[group] - 0.5) * 0.71 + (z - 0.5) * 0.17
    # A flick sheds a few longer, finer filaments at the margin.
    start = -(0.13 + 0.54 * p) + drift * (0.1 + 0.23 * k)
    stop = 0.12 + 0.22 * a + drift * (0.12 + 0.25 * s)
    q = start[:, None] * (1 - t) + stop[:, None] * t
    side = offset[:, None] + slope[:, None] * q + arc[:, None] * q * q
    side += 0.0027 * np.sin(q * 17.0 + j[:, None] * 6.28) + 0.4 * q * q * q
    radius = (0.0006 + 0.0055 * b**4 + 0.006 * r**16)[:, None] * (
        np.maximum(0.0, np.sin(t * np.pi)) ** 1.22
    )
    cs, sn = cos(angle), sin(angle)
    xy = np.stack((q * cs - side * sn, q * sn + side * cs), axis=-1)
    edge = radius[:, :, None] * np.float32([-sn, cs])
    paths = np.concatenate((xy + edge, (xy - edge)[:, ::-1]), 1)
    paths = (paths * h + np.float32([origin[0] * w, origin[1] * h])) * 16.0
    field = np.zeros((h, w), "uint8")
    value = 0.22 + 0.76 * r**2
    for i in value.argsort():
        cv.fillPoly(
            field, [paths[i].astype("i")], int(255 * value[i]), cv.LINE_AA, shift=4
        )
    return field.astype("f") / 255.0


def _mist(shape, origin, angle, age, seed):
    """Fine pinpricks suspended between the large flakes and the paper."""
    h, w = shape
    j, r, k, b, p, s, a, z = _spray(seed)
    x, y = np.float32([origin[0] * w, origin[1] * h])
    layer = np.zeros((h, w), "uint8")
    distance = 1.0 - np.exp(-age * 8.0)
    for i in range(4):
        theta = angle + 6.283185 * np.roll(j, 13 * i)
        length = h * (0.04 + 0.73 * distance) * np.roll(r, 111 * i) ** 1.7
        drift = (np.roll(b, 29 * i) - 0.5) * h * 0.63
        u = np.rint(x + np.cos(theta) * length + cos(angle) * drift).astype(int)
        v = np.rint(
            y
            + np.sin(theta) * length
            + sin(angle) * drift
            + distance * distance * h * s * 0.15
        ).astype(int)
        good = (u >= 0) & (v >= 0) & (u < w) & (v < h)
        layer[v[good], u[good]] = np.uint8(34 + 221 * np.roll(k, 19 * i)[good])
    return (
        cv.GaussianBlur(layer.astype("f") / 255.0, (0, 0), max(0.57, h * 0.0011))
        * max(0.8, h / 650.0) ** 1.7
    )


def _brush_impact(color, raw, matte, hit, age, exposure, paper, saturation, seed):
    """Directional white-ink wipe, wet contact, and a suspended dry trail.

    Projected punch speed includes camera foreshortening. Give the stroke
    a shallower rake in the gate unless an observed tangent is available.
    A replay resumes the suspended particles and peels off the trail.
    """
    replay = hit.get("replay", False)
    direction = hit["angle"]
    angle = float(
        hit.get("brush_angle", np.arctan2(0.36 * sin(direction), cos(direction)))
    )
    origin = (float(hit["x"]), float(hit["y"]))
    h, w = matte.shape
    _, u, v = _view(h, w)
    x = (u - origin[0]) * (w / h)
    y = v - origin[1]
    q = x * cos(angle) + y * sin(angle)
    r = y * cos(angle) - x * sin(angle)
    t = float(0.205 + 0.33 * age if replay else age)
    pressure = 1.0 - ramp(0.005, 0.15, t)
    reveal = ramp(0.02, 0.55, age) if replay else 0.0
    restore = reveal * float(_sat((saturation - 26) / 62))
    fade = 1.0 - ramp(0.37, 0.615, age) if replay else 1.0
    weight = fade * float(np.clip(hit.get("strength", 1.0) ** 0.36, 0.65, 1.28))
    width = 0.155 + 0.07 * pressure + 0.023 * paper - 0.075 * reveal
    energy = (
        weight
        * (0.47 + 0.43 * exposure + 0.44 * pressure + 0.18 * paper)
        * (1 - 0.75 * reveal)
    )
    # Three scales of coherent wet streaks. Turbulence rides the pressure
    # front so slow motion keeps the same fine structure throughout a hold.
    distance = 1 - np.exp(-t * 9.0)
    warp = _noise(398 * q - 97 * distance, 721 * r, 310)
    ripple = _noise(380 * q - 210 * distance, 1960 * r + 13 * warp, 17)
    edge = r + 0.021 * warp + 0.006 * ripple - 0.36 * q * q * q
    fibre = _noise(265 * q - 138 * distance, 5155 * edge + 13 * ripple, 811)
    papergrain = _noise(6100 * x, 6100 * y, 21)
    flow = _sat((q + 0.48 + 0.21 * pressure - 0.21 * reveal + 0.056 * warp) * 4)
    flow *= _sat((0.48 + 0.48 * distance - q + 0.06 * ripple) * 8)
    taper = width * (0.85 + 0.38 * _sat(q * 3)) + 0.024 * warp
    pools = _sat(
        1.2 - np.abs(edge) / np.maximum(0.023, taper) + 0.19 * fibre + 0.12 * papergrain
    )
    wet = flow * pools * _sat(0.73 + 0.3 * fibre + 0.33 * warp)
    paths = _bristles((h, w), origin, angle, t, seed)
    streak = paths * _sat(0.83 + 0.41 * fibre + 0.21 * ripple + 0.31 * papergrain)
    splash = _chips(matte.shape, origin, angle, t, seed)
    dust = _mist(matte.shape, origin, angle, t, seed + 9)
    # White paper holds fine facial contrast. Restore chroma in the
    # recovery instead of resetting to another white hit on the cut.
    y0 = cv.cvtColor(raw, cv.COLOR_RGB2GRAY).astype("f")
    pigment = raw.astype("f") - y0[..., None]
    color += pigment * (0.13 * (1 - paper) + 0.54 * restore) * matte[..., None]
    light = _sat((y0 - 9.0) / 175.0)
    color += _dye(matte * light * (1.0 - restore), (49, 49, 49))
    color += _dye(1.0 - matte, (24 * paper, 27 * paper, 34 * paper))
    glaze = np.exp(-((q + 0.035) ** 2 * 3.6 + (r / width) ** 2 * 0.39))
    bloom = np.exp(-((q + 0.06) ** 2 * 2.14 + (r / 0.338) ** 2 * 0.96))
    # Keep the trailing hand and head clear. The strike itself sits on
    # the nearer layer so a broad shoulder cannot occlude the entire fan.
    color += _dye((bloom * 0.47 + glaze * 0.69) * energy, (166, 154, 144))
    color += _dye(wet * energy, (386, 386, 368))
    color += _dye(_soft(streak, 0.026) * weight, (147, 145, 142))
    color += _dye(streak * weight * (1.0 - 0.51 * reveal), (438, 437, 430))
    color += _dye((splash * 0.45 + dust * 1.65) * weight, (415, 389, 363))
    return color


def _wash(color, raw, matte, sec, speed, whites, saturation, *, grip):
    """Spill highlights into disturbed air as the bodies turn and separate.

    The soft field comes from the rendered material boundaries. A measured
    light pulse controls the optical spread, even across a cut without a hit.
    """
    h, w = matte.shape
    _, u, v = _view(h, w)
    light = cv.cvtColor(raw, cv.COLOR_RGB2GRAY).astype("f")
    broad = _soft(light, 0.061)
    sheen = _sat((light - _soft(light, 0.013)) * 0.031)
    spark = _sat((light - 118) / 104) * matte
    spin = ramp(2.0, 7.5, speed)
    warm = ramp(71.0, 96.0, saturation)
    power = ramp(0.13, 0.93, whites)
    # Advect at two scales. The draft swirls around the axes of the bodies,
    # retaining motion through a locked grip and accelerating into the turn.
    x, y = (u - 0.5) * (w / h), v - 0.5
    phase = sec * 1.75
    a = x * cos(phase) + y * sin(phase)
    b = y * cos(phase) - x * sin(phase)
    curl = _noise(342 * a + sec * 126, 384 * b, 491)
    wind = _noise(480 * a, 710 * b + curl * 66, 312)
    vapour = _sat(0.53 + 0.21 * wind + 0.22 * curl)
    veil = _soft(spark, 0.088) * (0.46 + vapour)
    color += _dye(sheen * matte, (34, 29, 24))
    color += _dye(_sat((broad - 75) / 116) * matte, (10, 9, 7))
    color += _dye(veil * (0.17 + power), (185, 164, 140))
    color += _dye(vapour * (1 - matte) * (0.19 + spin), (66, 39, 18))
    if grip:
        # Preserve the low, dark contact creases before the grip releases.
        ridge = _sat((light - broad) / 86)
        color += _dye(ridge * matte, (24, 20, 18))
        # Maintain the original set beneath the moving flare. Contact sheets
        # tend to lose small holes between the arms on a long lens.
        atmosphere = (0.14 + 0.18 * vapour + 0.57 * warm) * (1 - matte)
        color += (raw.astype("f") - color) * _sat(atmosphere)[..., None]
        color += _dye((1 - matte) * warm, (46, 9, -18))
        color += (
            (raw.astype("f") - light[..., None])
            * matte[..., None]
            * (0.06 + 0.37 * warm)
        )
        color += _dye(
            power * (0.18 + 0.32 * vapour + _sat(broad / 156)),
            (167, 143, 117),
        )
    # Use a polar velocity field for airborne flakes. Deterministic positions
    # and changes in depth allow arbitrary seeks without particle state.
    j, r, k, _, p, s, _, z = _spray(89)
    theta = j * 6.283 + phase * (0.45 + k * 0.38)
    depth = 0.05 + r * 0.92
    sx = np.rint(w * 0.5 + h * np.cos(theta) * depth).astype(int)
    sy = np.rint(h * (0.5 + np.sin(theta) * depth)).astype(int)
    valid = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
    particles = np.zeros((h, w), "uint8")
    for i in np.flatnonzero(valid & (s > 0.6)):
        reach = h * spin * (0.001 + 0.016 * p[i] ** 5)
        end = (
            round(sx[i] - sin(theta[i]) * reach),
            round(sy[i] + cos(theta[i]) * reach),
        )
        cv.line(particles, (sx[i], sy[i]), end, int(z[i] * 253), 1, cv.LINE_AA)
    color += _dye(
        particles.astype("f") * (0.22 + 0.54 * spin + power) * (1 - 0.54 * matte),
        (1.2, 1.03, 0.81),
    )
    air = _soft(spark, 0.137) + 0.45 * _soft(matte, 0.097)
    rim = _sat(0.56 + 0.37 * wind + 0.23 * curl)
    spin_gain = spin * (0.20 + 0.80 * warm) if grip else ramp(0.10, 0.47, whites)
    color += _dye(air * (0.14 + rim) * spin_gain, (161, 112, 60))
    color += _dye((0.51 * veil + 0.49 * spark) * spin_gain, (90, 62, 32))
    amount = 0.086 * spin * (0.56 + 0.44 * warm)
    return zoom_exposure(color, amount, mix=0.53, samples=7)


def _surge(color, raw, matte, hit, age, whites, saturation, seed):
    """Propagate the overpressure beyond the bristles across the whole gate.

    The wet front rolls past the contact and then hangs in the air. Ink
    settles to a thin wake during the replay as colour and silhouettes return.
    """
    replay = hit.get("replay", False)
    direction = float(hit["angle"])
    angle = float(
        hit.get("brush_angle", np.arctan2(0.36 * sin(direction), cos(direction)))
    )
    origin = (float(hit["x"]), float(hit["y"]))
    h, w = matte.shape
    _, u, v = _view(h, w)
    x, y = (u - origin[0]) * (w / h), v - origin[1]
    q, r = x * cos(angle) + y * sin(angle), y * cos(angle) - x * sin(angle)
    t = 0.205 + 0.41 * age if replay else age
    peak = 1.0 - ramp(0.022, 0.17, t)
    reveal = ramp(0.0, 0.50, age) if replay else 0.0
    exposure = ramp(0.19, 0.62, whites)
    energy = (0.49 + 0.39 * exposure + 0.45 * peak) * (1.0 - reveal)
    drift = 1 - np.exp(-7.0 * t)
    wave = _noise(q * 307 - 115 * drift, r * 588, 427)
    plume = _noise(417 * q - 177 * drift + 27 * wave, 942 * r - 53 * wave, 318)
    grain = _noise(872 * q - 220 * drift, 3117 * r + 52 * plume, 312)
    billow = _sat(0.51 + 0.27 * wave + 0.20 * plume + 0.075 * grain)
    # Colour the troughs cool and rake the highlights across the skin.
    light = cv.cvtColor(raw, cv.COLOR_RGB2GRAY).astype("f")
    hue = raw.astype("f") - light[..., None]
    chroma = ramp(36, 106, saturation)
    shade = _sat((108 - light) / 92)
    color += _dye(shade * matte, (1, 3, 8 + 27 * chroma))
    color += hue * (0.05 - 0.16 * chroma) * matte[..., None]
    color += _dye((1 - matte) * chroma * (0.83 + 0.54 * billow), (71, 57, 50))
    # The foreground crest overtakes the directional jet. Leave negative
    # space between fingers and dark hair as the front crosses them.
    axis = q + 0.13
    radius = 0.32 + 0.19 * peak + 0.08 * billow
    haze = np.exp(-((axis / (0.78 + 0.3 * peak)) ** 2 + (r / radius) ** 2))
    spray = _sat(
        1.51
        - np.sqrt((axis / 0.85) ** 2 + (r / radius) ** 2)
        + (billow - 0.5) * 0.69
        + 0.08 * grain
    )
    glint = _sat((light - 57) / 142)
    bloom = _soft(glint * matte, 0.035)
    mist = (0.16 + 0.41 * billow) * (1 - matte + matte * (0.12 + 0.25 * glint))
    wash = (spray * (0.48 + 0.52 * billow) + 0.43 * haze) * (
        1 - matte * shade * (0.62 - 0.35 * peak)
    )
    # Let relief re-emerge through the expanding edge. The visible bank
    # carries the outstretched arm, face and knuckles during the held pose.
    bank = _sat((q + 1.14) / 0.62)
    wash *= 1.0 - matte * (1.0 - bank) * (0.85 - peak * 0.57)
    cover = (1 - peak) * (1 - reveal) * matte * (1 - bank)
    color -= _dye(cover * (0.5 + 0.5 * glint), (45, 44, 39))
    color += _dye(wash * energy, (204, 187, 163))
    color += _dye((mist + bloom * 0.18) * energy, (127, 129, 138))
    # A shallow second cone carries particles past the fist. Its centre is
    # downstream in screen space; its clock matches the frozen main emission.
    centre = (origin[0] - cos(angle) * 0.21 * h / w, origin[1] - sin(angle) * 0.21)
    grit = _chips(matte.shape, centre, angle + np.pi, t + 0.053, seed + 3)
    dust = _mist(matte.shape, centre, angle, t + 0.16, seed + 5)
    suspended = 1 - ramp(0.42, 0.61, age) if replay else 1.0
    color += _dye((grit * 0.86 + dust * 2.03) * suspended, (300, 290, 263))
    exposed = _shoulder(color, toe=173 + 17 * peak)
    return zoom_exposure(exposed, 0.11 * peak, center=origin, mix=0.74, samples=11)


def finish(
    tone,
    raw,
    mask,
    frame,
    evidence,
    events,
    *,
    cue,
    fps=60.0,
    read_contact=False,
    brush=False,
    engulf=False,
):
    """Grade and paint a shot. Supply cue=(kind, seconds_from_cut) for
    'release', 'grip', or 'drive'. Contact events remain on the source clock.
    Input masks are uint8 coverage. Does not alter source plates.
    read_contact protects the pair in a drive, including its suspended pose.
    brush opts a drive into a front-layer ink burst instead. Event
    brush_angle is an optional clockwise screen angle in radians.
    engulf enables airborne grip debris, light spill and full-gate brush
    pressure. The ink hold follows measured whites, the replay disperses it.
    """
    role, sec = cue
    tone = np.asarray(tone, dtype="f")
    if tone.shape != raw.shape or len(tone.shape) != 3 or tone.shape[2] != 3:
        raise ValueError("expected matching RGB exposures")
    if fps <= 0 or not np.isfinite(fps):
        raise ValueError("invalid capture rate")
    matte = _mask(mask, raw)
    _, _, speed, _, whites, saturation = map(float, evidence)
    if role == "release":
        rgb = _lacquer(tone, raw, matte, float(sec), whites)
    elif role in ("grip", "drive"):
        strike = max(
            (h for h in events if h["frame"] <= frame),
            key=lambda a: a["frame"],
            default=None,
        )
        paper = float(_sat((51 - saturation) / 28)) if role == "drive" else 0.0
        rgb = _pressure(tone, raw, matte, role == "drive", paper)
        if engulf and (role == "grip" or strike is None):
            rgb = _wash(
                rgb,
                raw,
                matte,
                float(sec),
                speed,
                whites,
                saturation,
                grip=role == "grip",
            )
        strength = float(_sat((whites - 0.17) * 1.61))
        if strike is not None:
            elapsed = (frame - strike["frame"]) / fps
            if role == "drive" and not strike.get("replay"):
                elapsed = min(elapsed, 0.182) + max(elapsed - 0.182, 0.0) * 0.013
            if (brush or engulf) and role == "drive":
                primary = max(
                    (
                        h["frame"]
                        for h in events
                        if h["frame"] <= frame and not h.get("replay")
                    ),
                    default=strike["frame"],
                )
                rgb = _brush_impact(
                    rgb,
                    raw,
                    matte,
                    strike,
                    elapsed,
                    strength,
                    paper,
                    saturation,
                    int(primary),
                )
                if engulf:
                    return _surge(
                        rgb,
                        raw,
                        matte,
                        strike,
                        elapsed,
                        whites,
                        saturation,
                        int(primary),
                    )
                return np.float32(_shoulder(rgb))
            if read_contact and role == "drive":
                rgb = _readable_contact(
                    rgb, raw, matte, strike, elapsed, strength, paper, saturation
                )
                return np.float32(_shoulder(rgb))
            rgb = _blow(rgb, strike, float(elapsed), strength, paper)
        rgb += _dye(
            _soft(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), 0.063) * strength,
            (0.29, 0.23, 0.18),
        )
        rgb += np.float32([21.0, 18.0, 17.0]) * strength
    else:
        raise ValueError("unknown shot cue")
    return np.float32(_shoulder(rgb))
