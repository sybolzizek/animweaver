"""Material response on registered surface fields from negative_resolve.

The rendered plate is the illumination, including the incident chromaticity.
An optional registered design supplies surface contrast, not image-space RGB.
Microscopic roughness, fine relief and weave are filtered in rest space.
"""

import cv2 as cv
import numpy as np
from functools import lru_cache
from .surface_fields import field_range as _ramp


def field_range(x, a, b):
    return _ramp(x, np.float32(a), np.float32(b)).astype("f")


def _blur(x, s):
    return cv.GaussianBlur(x, (0, 0), s)


def _norm(x):
    return (x - np.mean(x)) / max(1.0e-6, np.std(x))


def _rand(r, size, period):
    dim = max(2, round(size / period))
    return cv.resize(
        r.standard_normal((dim, dim)).astype("f"),
        (size, size),
        interpolation=cv.INTER_CUBIC,
    )


def _scuff(r, side):
    lines = np.zeros((side, side), "uint8")
    for _ in range(side // 2):
        a = r.uniform(0, side, size=2)
        direction = r.normal()
        b = np.array([np.cos(direction), np.sin(direction)]) * r.uniform(2, 21)
        for k in range(r.integers(1, 4)):
            p = a + r.normal(0, 1.45, 2)
            cv.line(
                lines,
                tuple(np.int32(p)),
                tuple(np.int32(p + b)),
                int(r.integers(42, 235)),
                1,
                cv.LINE_AA,
            )
    q = lines.astype("f") / 255.0
    return q - 0.78 * np.roll(q, 1, axis=0)


def _beads(r, side):
    pts = np.ones((side, side), "uint8")
    pts[tuple(r.integers(0, side, (2, side * 2)))] = 0
    dist = cv.distanceTransform(pts, cv.DIST_L2, 5)
    density = field_range(_rand(r, side, 35), -0.65, 1.22)
    dome = np.maximum(0.0, 1.0 - (dist / (1.6 + 2.7 * density)) ** 2)
    return (
        _blur(dome, 0.74) - np.roll(_blur(dome, 0.9), (-2, -1), axis=(0, 1))
    ) * density


def _pyramid(data):
    return [data, _blur(data, 1.18), _blur(data, 3.6)]


def gilding(reference, *, seed=90):
    """Normalized copper reflectance bands in registered UV space.

    Channel order is fine pigment, edge polishing, surface relief and wetness.
    Keep projected photo lighting out of broad body and eye-socket shadows.
    """
    lum = cv.cvtColor(reference, cv.COLOR_BGR2GRAY).astype("f")
    h, w = lum.shape
    P = max(h, w)
    r = np.random.default_rng(seed)
    fine, mid, wide = (_blur(lum, s) for s in (1.3, 5.1, 21.0))
    tone = np.clip(
        (lum - fine) / 34.0 + (fine - mid) / 47.0 + (mid - wide) / 154.0, -1.3, 1.6
    )
    ridge = np.clip((fine - mid) / 73.0 + (mid - wide) / 124.0, -0.8, 1.0)
    blemish = (
        _rand(r, P, 34)[:h, :w] * 0.57
        + _rand(r, P, 8)[:h, :w] * 0.38
        + _rand(r, P, 2.1)[:h, :w] * 0.32
    )
    oxide = field_range(blemish - 0.9 * ridge, 0.32, 1.13)
    dent = _rand(r, P, 2.4)[:h, :w] * 0.22 + _rand(r, P, 1)[:h, :w] * 0.24
    scratch = _scuff(r, P)[:h, :w]
    drop = _beads(r, P)[:h, :w]
    return _pyramid(
        np.dstack([tone + dent * 0.39, ridge, oxide, scratch * 1.8 + drop]).astype("f")
    )


@lru_cache(4)
def cloth_atlas(kind, *, seed=215):
    """Rest-space texture tile. Scale is specified by the caller."""
    r = np.random.default_rng(seed)
    P = 1024
    fine = _rand(r, P, 1.0)
    ground = _rand(r, P, 29.0)
    lump = _rand(r, P, 7.0)
    warp = _rand(r, P, 46.0)
    yy, xx = np.mgrid[:P, :P].astype("f")
    if kind in ("cloth", "brocade"):
        u, v = (
            (xx + 1.8 * warp + 0.7 * lump) * np.pi * 2 / P,
            (yy + 2.8 * ground + 0.45 * lump) * np.pi * 2 / P,
        )
        twill = (
            np.sin(u * 176 + v * 120)
            + np.sin(v * 255 + 0.44 * np.sin(u * 176)) * 0.62
            + 0.7 * fine
        )
        slub = np.sin(u * 69) * 0.28 + 0.26 * ground + 0.21 * lump
        # Two families of crossing satin floats, alternating warp direction.
        fold = np.sin(4 * u + 4 * v + 1.7 * np.cos(v * 8)) + np.cos(
            4 * u - 4 * v + 1.4 * np.sin(u * 8)
        )
        tracery = np.exp(-(((abs(fold) - 0.51) / 0.102) ** 2)) + 0.3 * np.exp(
            -(((abs(fold) - 0.28) / 0.077) ** 2)
        )
        sheen = tracery * (0.7 + 0.21 * np.sin(u * 98 + v * 97) + 0.11 * fine)
        tex = [twill, slub, sheen, 0.26 * _beads(r, P)]
    else:
        pits = np.ones((P, P), "uint8")
        pits[tuple(r.integers(0, P, (2, 52000)))] = 0
        dist = cv.distanceTransform(pits, cv.DIST_L2, 5)
        pores = _norm(dist) * 0.61 + 0.45 * fine + 0.35 * lump
        relief = _norm(
            cv.Sobel(_blur(pores, 0.7), cv.CV_32F, 1, 0)
            + cv.Sobel(_blur(pores, 0.7), cv.CV_32F, 0, 1)
        )
        grain = 0.52 * ground + 0.31 * lump + 0.17 * fine
        perlin = field_range(-grain, 0.22, 0.98)
        veins = np.exp(-(((warp + 0.18 * lump) * 6.0) ** 2)) * perlin
        tex = [
            0.69 * relief - 0.4 * pores,
            grain,
            _scuff(r, P) - 0.6 * veins,
            _beads(r, P),
        ]
    return _pyramid(np.dstack(tex).astype("f"))


def filtered(pyramid, coord):
    """Bilinear samples with two continuous mip transitions."""
    shape = np.float32(pyramid[0].shape[1::-1])
    st = coord * shape - 0.5
    dx = np.max(np.abs(np.diff(st, axis=1, append=st[:, -1:])), 2)
    dy = np.max(np.abs(np.diff(st, axis=0, append=st[-1:])), 2)
    rate = np.maximum(dx, dy)

    def read(x):
        return cv.remap(x, st, None, cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP)

    a, b, c = map(read, pyramid)
    a += field_range(rate, 1.85, 4.5)[:, :, None] * (b - a)
    return a + field_range(rate, 4.5, 12.0)[:, :, None] * (c - a)


def _treat(src, signal, kind):
    blue, green, red = cv.split(src)
    lum = green * 0.58 + red * 0.32 + blue * 0.10
    light = field_range(lum, 1.0, 52.0)
    a, b, c, d = cv.split(signal)
    if kind == "bronze":
        # Conserve the shot's direct reflection. Keep the aged finish darker
        # inside the recesses and let more of the specular through on raised edges.
        shine = field_range(lum, 65, 215)
        raw = src * np.float32([1.03, 0.985, 0.935])
        factor = 0.887 + 0.18 * shine + 0.42 * a + 0.14 * b - 0.32 * c
        finish = raw * np.maximum(0.28, factor[:, :, None])
        gold = (
            np.maximum(b, 0.0) * 44.0 + (a * 0.37 + d) * (19.0 + 38.0 * shine)
        ) * light
        finish += gold[:, :, None] * np.float32([0.77, 1.0, 1.24])
        finish += (c * light)[:, :, None] * np.float32([13.0, 5.0, -6.0])
        # Smooth shoulder in the specular toe-to-white interval. Preserve rain,
        # instead of turning the polished crest into a clipped white band.
        crest = np.maximum(0.0, finish - 185.0)
        finish -= crest - 70.0 * crest / (70.0 + crest)
        return 0.21 * src + 0.79 * finish
    if kind in ("brocade", "cloth"):
        # Preserve dark silk folds but recover detail in the fill.
        brocade = kind == "brocade"
        lum_gate = field_range(lum, 1.0, 29.0) * (1.0 - field_range(lum, 90.0, 190.0))
        gloss = (10.0 + 8.0 * b + 5.0 * a + 37.0 * d) * lum_gate
        if brocade:
            gloss += c * (21.0 + np.minimum(63.0, lum * 0.75)) * lum_gate
        add = (
            np.float32([0.70, 0.96, 1.2]) if brocade else np.float32([1.09, 0.94, 0.86])
        )
        return (
            src * (0.99 + 0.15 * b[:, :, None] + 0.029 * a[:, :, None])
            + gloss[:, :, None] * add
        )
    spec = field_range(lum, 24, 142)
    energy = field_range(lum, 2, 29)
    rain = 0.0 if kind == "rubber" else d
    highlights = (
        a * (5.0 + 6.0 * spec) + b * 4.0 + c * 43.0 + rain * (105.0 + 64.0 * spec)
    ) * energy
    warm = np.float32([0.99, 1.0, 1.055])
    out = (
        src * (1.015 + 0.133 * b[:, :, None])
        + (highlights + energy * 3.5)[:, :, None] * warm
    )
    if kind == "rubber":
        out = src * 0.67 + out * 0.38
    return out


def enrich(image, tag, active, labels, metal, *, gain=1.0):
    """Resolve one calibrated BGR plate. Inactive pixels are byte-identical."""
    if image.dtype != np.uint8 or image.shape[:2] != tag.shape:
        raise ValueError("Expected matching BGR plate and depth labels")
    out = image.copy()
    for name, code in labels.items():
        if not code:
            continue
        x, y, w, h = cv.boundingRect(np.uint8(tag == code))
        if w * h == 0:
            continue
        roi = np.s_[y : y + h, x : x + w]
        gate = tag[roi] == code
        edge = cv.distanceTransform(gate.astype("uint8"), cv.DIST_L2, 3)
        alpha = field_range(edge, 0.84, 4.0) * gain
        source = image[roi].astype("f")
        tex = metal if name == "bronze" else cloth_atlas(name)
        signal = filtered(tex, active[roi])
        result = _treat(source, signal, name)
        delta = (result - source) * alpha[:, :, None]
        # A short optical footprint subdues the last fraction of a texel.
        if h > 1 and w > 1:
            delta = cv.GaussianBlur(delta, (3, 3), 0.49)
        res = np.clip(source + delta, 0.0, 255.0)
        out[roi][gate] = np.rint(res[gate]).astype(np.uint8)
    return out


def focus_detail(source, finished, z, focus):
    """Integrate only the material residual through a thin lens.
    focus is (target distance in metres, focal length mm, f-number, sensor mm).
    An absent lens denotes a plate rendered without depth of field.
    """
    if focus is None:
        return finished
    dist, focal_mm, aperture, gate_mm = focus
    f = focal_mm * 0.001
    if not np.isfinite(focus).all() or min(*focus, dist - f) <= 0:
        raise ValueError("Invalid lens")
    if z.shape != source.shape[:2] or source.shape != finished.shape:
        raise ValueError("Mismatched depth and image")
    active = np.any(finished != source, axis=2)
    x, y, w, h = cv.boundingRect(np.uint8(active))
    if w * h == 0:
        return source.copy()
    roi = np.s_[y : y + h, x : x + w]
    sigma = f * focal_mm * source.shape[1] / (4.0 * aperture * gate_mm * (dist - f))
    sigma = sigma * np.abs(1.0 - dist / np.maximum(z[roi], 1.0e-6))
    sigma = np.where(np.isfinite(z[roi]), sigma, 0.0).astype("f")
    a = source[roi].astype("f")
    delta = finished[roi].astype("f") - a
    out = delta.copy()
    for lo, hi in ((0.26, 0.91), (0.91, 2.35), (2.35, 4.5)):
        if sigma.max() <= lo:
            break
        out += field_range(sigma, lo, hi)[:, :, None] * (_blur(delta, hi) - out)
    result = source.copy()
    result[roi] = np.where(
        active[roi][:, :, None],
        np.clip(a + out + 0.5, 0.0, 255.0).astype("uint8"),
        source[roi],
    )
    return result
