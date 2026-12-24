"""Projected kinetic brush strokes for moving contacts and travelling pressure fronts."""

from functools import lru_cache

import cv2 as cv
import numpy as np
from .impact_finish import _pigment, _soft


@lru_cache(12)
def _brush(seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.0, 1.0, (34, 7)).astype("f")


def _ribbon(samples, count):
    path = np.asarray(samples, np.float32)
    if (
        path.ndim != 2
        or path.shape[1] != 2
        or len(path) < 2
        or not np.isfinite(path).all()
    ):
        raise ValueError("Expected finite screen positions in time order")
    pad = np.vstack((2 * path[0] - path[1], path, 2 * path[-1] - path[-2]))
    indices = np.linspace(0, len(path) - 1, count, dtype="f")
    start = np.minimum(indices.astype(int), len(path) - 2)
    a, b, c, d = [pad[start + j] for j in range(4)]
    t = (indices - start).astype("f")[:, None]
    return b + 0.5 * t * (
        c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a))
    )


def trace(
    rgb,
    samples,
    *,
    width=0.052,
    power=1.0,
    phase=0.0,
    seed=13,
    tint=(1.0, 0.49, 0.08),
    front=False,
):
    """Stroke the path from oldest to current exposure. No input mutation.

    Normed XY points, origin at the top left. Width is relative to frame height.
    With front=True a bowed leading edge grows perpendicular to motion.
    """
    if (
        rgb.ndim != 3
        or rgb.shape[2] != 3
        or width <= 0
        or not np.isfinite([width, power, phase]).all()
    ):
        raise ValueError("Invalid RGB tracing parameters")
    width, power, phase = float(width), float(power), float(phase)
    h, w = rgb.shape[:2]
    f = rgb.astype("f", copy=True)
    path = _ribbon(samples, 65) * np.float32([w, h])
    if power <= 0 or np.linalg.norm(np.ptp(path, axis=0)) < 0.004 * h:
        return f
    tangent = np.gradient(path, axis=0)
    tangent /= np.maximum(1.0e-5, np.linalg.norm(tangent, axis=1, keepdims=True))
    normal = tangent[:, ::-1] * np.float32([-1, 1])
    layer = np.zeros((h, w), np.uint8)
    flakes = layer.copy()
    u = np.linspace(0, 1, len(path), dtype="f")
    t = phase * 10
    span = width * h
    strands = _brush(seed)
    # Fleet fine tips around a heavy, tapering stroke. Perturb the normal,
    # not the projected contact. A warped dry-brush mask breaks the edges.
    for j, (r, src, flow, drift, prob, len_, rad) in enumerate(strands):
        x = u * (0.90 + 0.1 * len_) if j >= 5 else u
        weight = x**0.83 * (1 - 0.78 * x**9)
        bias = span * (
            (r * 0.65 + 0.42 * np.sin(x * (5 + src) + t + prob * 4)) * weight
            + 0.5 * drift * (1 - x)
        )
        center = path + bias[:, None] * normal
        centre = center + np.minimum(0.0, len_) * tangent * (1 - u[:, None]) * span
        off = (
            span
            * (0.19 if j < 5 else 0.028 * (0.85 + 0.64 * flow))
            * weight[:, None]
            * normal
        )
        end = 65 if j < 5 else int(48 + 16 * len_)
        poly = np.vstack(((centre + off)[:end], (centre - off)[:end][::-1]))
        cv.fillPoly(
            layer,
            [np.rint(poly).astype("i")],
            int(217 + prob * 36) if j < 5 else int(148 + prob * 75),
            cv.LINE_AA,
        )
        frac = int(49 + 14 * flow)
        head = path[frac] + span * (
            normal[frac] * rad * 1.6 - tangent[frac] * (1 - drift)
        )
        tail = head - span * tangent[frac] * (0.04 + 0.24 * prob**2)
        cv.line(
            flakes,
            np.rint(tail).astype("i"),
            np.rint(head).astype("i"),
            int(147 + 87 * r),
            1 + (j % 7 == 0),
            cv.LINE_AA,
        )
    if front:
        end = path[-1]
        arc = u * 2 - 1
        for i in range(14):
            v = arc * (1 + 0.11 * np.sin(i))
            p = end + span * (
                normal[-1] * v[:, None] * 1.07
                - tangent[-1]
                * (0.09 * i + v[:, None] ** 2 * (1.1 + 0.22 * np.sin(i * 1.36 + t)))
            )
            thick = (
                span
                * (0.005 + 0.073 * (1 - i / 14) ** 2)
                * (1 - arc**2)[:, None]
                * tangent[-1]
            )
            cv.fillPoly(
                layer,
                [np.rint(np.vstack((p + thick, (p - thick)[::-1]))).astype("i")],
                240 - i * 12,
                cv.LINE_AA,
            )
    small = cv.resize(layer, (w // 2, h // 2), interpolation=cv.INTER_AREA)
    y, x = np.indices(small.shape, dtype="f")
    pigment = _pigment(seed % 5)
    n = cv.remap(
        pigment,
        x * 1.53 - phase * 130,
        y * 1.76 + t * 3,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_WRAP,
    )
    warped = cv.remap(
        small,
        x + span * 0.024 * n,
        y + span * 0.018 * np.roll(n, 23, axis=0),
        cv.INTER_LINEAR,
    )
    wet = cv.resize(np.float32(warped) * np.clip(1 + n * 0.47, 0.03, 1.3), (w, h))
    wet += flakes.astype("f") * 0.92 + 0.25 * layer
    # Tight white filament and a weaker, wider spill. Compress only the
    # incremental energy, so overlapping passes don't erase the moving body.
    hot = np.maximum(0.0, wet - 155)
    emission = power * (
        (0.48 * wet + 0.39 * _soft(wet, 0.018) + 0.42 * _soft(wet, 0.062))[..., None]
        * np.float32(tint)
        + hot[..., None] * 0.83
    )
    room = np.maximum(28.0, 272.0 - f)
    f += room * (-np.expm1(-emission / room))
    return f
