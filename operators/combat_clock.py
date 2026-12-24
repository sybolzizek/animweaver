"""Measure an exposure clock and solve a two-body follow-through before IK."""

from __future__ import annotations

import numpy as np
from .kinetic_chain import normal_impulse, recoil
from .strike_response import clock
from .partner_motion import solve_pair


def observe(video, frames, crop):
    """Keep only low-dimensional per-exposure evidence, no color or motion plates."""
    import cv2 as cv

    cv.setNumThreads(2)
    clip = cv.VideoCapture(str(video))
    fps = clip.get(cv.CAP_PROP_FPS)
    x, y, w, h = crop
    if not clip.isOpened() or fps <= 0 or min(x, y) < 0 or min(w, h) < 1:
        raise ValueError("Unreadable capture")
    last = -1
    out = []
    prev = None
    try:
        for f in frames:
            if int(f) != f or f <= last:
                raise ValueError("Need increasing capture indices")
            while last < f:
                if not clip.grab():
                    raise EOFError(f)
                last += 1
            ok, p = clip.retrieve()
            if not ok:
                raise EOFError(f)
            p = cv.resize(
                p[y : y + h, x : x + w], (208, 117), interpolation=cv.INTER_AREA
            )[16:-15, 10:-10]
            g = cv.cvtColor(p, cv.COLOR_BGR2GRAY)
            if prev is None:
                prev = g
            energy = cv.absdiff(g, prev).mean()
            flow = cv.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 13, 3, 5, 1.1, 0)
            speed = np.percentile(np.linalg.norm(flow, axis=2), 72)
            out.append(
                [
                    f,
                    energy,
                    speed,
                    g.mean(),
                    (g >= 160).mean(),
                    cv.cvtColor(p, cv.COLOR_BGR2HSV)[:, :, 1].mean(),
                ]
            )
            prev = g
    finally:
        clip.release()
    return np.array(out), fps


def rephase(evidence, hits, anchors=()):
    """Use observed speed between contacts. Split pre-impact and recovery clocks."""
    t, delta, motion = np.asarray(evidence, float).T[:3]
    step = float(np.median(np.diff(t)))
    if np.any(np.diff(t) <= 0):
        raise ValueError("Sample times must increase")
    anchors = np.unique([t[0], t[-1], *anchors, *[h["frame"] for h in hits]])
    ix = np.searchsorted(t, anchors)
    if np.any(ix >= len(t)) or not np.allclose(t[ix], anchors):
        raise ValueError("All sync points must be on the exposure grid")
    # Do not convert a hard cut into extreme body speed.
    flux = 0.54 * np.minimum(delta / 32.0, 1.25) + 0.46 * np.minimum(motion / 6.0, 1.25)
    flux[delta > 57] = 0.8
    rates = 0.43 + flux
    for h in hits:
        if h.get("replay", False) or h["striker"] == "floor":
            continue
        i = np.searchsorted(t, h["frame"])
        power = np.clip(h["strength"], 0.55, 1.45)
        # Faster last step, a shorter fraction of a step after contact. More
        # frames are held only if image differences also settle.
        if i:
            rates[i] *= 1 + power * 0.75
        if i + 1 < len(t):
            rates[i + 1] *= np.clip(0.4 / power, 0.18, 0.56)
        if i + 2 < len(t) and delta[i + 2] < 25:
            rates[i + 2] *= 0.65
    src = t.copy()
    for a, b in zip(ix, ix[1:]):
        u = np.cumsum(rates[a + 1 : b + 1])
        src[a + 1 : b + 1] = t[a] + (t[b] - t[a]) * u / u[-1]
    src = t + np.clip(src - t, -step * 2, step * 2)
    return clock(t, list(zip(t, src)))


def _axis(p, k):
    z = np.array([0.0, 0.0, 1.0])
    left = p[k + ":shoulder.L"] - p[k + ":shoulder.R"]
    forward = np.cross(left, z)
    return forward / np.maximum(1e-6, np.linalg.norm(forward, axis=1, keepdims=True))


def _react(p, t, hits, masses, fps):
    """Apply short impulses to pelvis and trunk. Passive head motion trails the trunk.
    Keep hands and ankle contact constraints for a second IK pass."""
    axes = {actor: _axis(p, actor) for actor in "AB"}
    result = {k: np.zeros((10, len(t))) for k in "AB"}
    report = []

    def unit(a):
        return a / max(np.linalg.norm(a), 1e-7)

    for cue in hits:
        at = cue["frame"]
        idx = int(np.searchsorted(t, at))
        if idx == 0 or cue.get("replay"):
            continue
        key = cue["striker"]
        mark = cue["target"]
        b = mark[0]
        floor = key == "floor"
        ma, mb = masses
        prev = max(0, idx - 2)
        dt = (t[idx] - t[prev]) / fps
        vb = (p[mark][idx] - p[mark][prev]) / dt
        direction = np.array([0.0, 0.0, 1.0])
        if floor:
            va = np.zeros(3)
            ma, mb = 1e5, masses["AB".index(b)] * 0.58
        else:
            a = key[0]
            ma, mb = masses["AB".index(a)], masses["AB".index(b)]
            va = (p[key][idx] - p[key][prev]) / dt
            # Blend the line of approach with the contact's outward facing.
            approach = unit(p[mark][prev] - p[key][prev])
            forward = unit(p[b + ":core"][idx] - p[a + ":core"][idx])
            # A rising strike can approach the underside of the chin from
            # behind its projected centre. Respect the local closing axis.
            direction = unit(0.82 * approach + 0.18 * forward)
            ma *= 0.39 if "shoulder" in key else 0.2 if "foot" in key else 0.09
            mb *= (
                0.15
                if any(k in mark for k in ("chin", "neck", "brow", "knee"))
                else 0.42
            )
        opposing, received = normal_impulse(va, vb, direction, [ma, mb], 0.14)
        impulse = float(np.linalg.norm(received))
        # Signed impulses remain opposed. Do not treat a departing body as a strike.
        report.append(
            dict(
                frame=int(at),
                impulse=round(impulse, 3),
                normal=direction.tolist(),
                closing=round(float((va - vb) @ direction), 4),
            )
        )
        if impulse <= 0:
            continue
        amp = float(cue["strength"])
        sec = (t - at) / fps
        if floor:
            result[b][9] += (
                np.minimum(0.044, recoil(received, mb, sec, 21)[:, 2]) * 0.66
            )
            continue
        for k, j, gain in ((b, received, 1.0), (a, opposing, 0.27)):
            out = result[k]
            mass = masses["AB".index(k)]
            r = recoil(j, mass * 0.32, sec, 14.0) * gain * amp
            # Translation and angular residuals propagate at different rates.
            out[:2] += r[:, :2].T * 0.47
            out[2] -= r[:, 2] * 0.25
            n = axes[k][idx]
            left = np.array([-n[1], n[0], 0])
            point = p[mark][idx] - p[k + ":hip"][idx]
            torque = np.cross(point, j)
            torque *= min(1, 0.8 / max(1.0e-6, np.linalg.norm(point)))
            envelope = np.exp(-np.maximum(0, sec) * 2)
            body = (
                np.degrees(recoil(torque, mass * 0.075, sec, 15))
                * amp
                * gain
                * envelope[:, None]
            )
            head = (
                np.degrees(recoil(torque, mass * 0.054, sec - 0.032, 13))
                * amp
                * gain
                * envelope[:, None]
            )
            out[3] += body[:, 2]
            out[4] += body @ left
            out[5] -= body @ n
            out[6] += head[:, 2]
            out[7] += head @ left
            out[8] -= head @ n
    limits = np.array([0.041, 0.038, 0.045, 12.0, 11.0, 9.0, 15.0, 18.0, 13.0, 0.045])[
        :, None
    ]
    for k in result:
        result[k] = limits * np.tanh(result[k] / limits)
    return result, report


def solve(
    rest,
    roles,
    evidence,
    hits,
    *,
    sweeps=(),
    anchors=(),
    fps=60,
    masses=(77.0, 111.0),
    shots=(),
):
    """Lock contact times and optionally open visible pairs toward the camera.
    A shot must explicitly request readable actors for any staging change.
    """
    t = evidence[:, 0].copy()
    if not np.isfinite(evidence).all() or min(masses) <= 0 or fps <= 0:
        raise ValueError("Invalid take")
    phase = rephase(evidence, hits, anchors)
    if np.any(np.diff(phase) <= 0):
        raise ValueError("Non-monotonic clock")
    base = solve_pair(rest, roles, phase, sweeps=sweeps)
    responses, report = _react(base, t, hits, masses, fps)
    if shots:
        from .impact_lens import open_pair

        open_pair(shots, t, roles, responses)
    updated = [dict(role, response=responses[k]) for k, role in zip("AB", roles)]
    moved = solve_pair(rest, updated, phase, sweeps=sweeps)
    moved.update(time=t, phase=phase)
    return moved, report
