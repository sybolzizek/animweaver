"""Retarget a turning two-person strike to the far actor's back.

Retain the cut clock and launch/landing. Change the support steps before IK,
measure range to the actual fist, and keep recoil inside that reach envelope.
"""

from copy import deepcopy
import numpy as np
from .partner_motion import _setup, solve_pair
from .combat_clock import _react
from .intent import ease


def _plant(role, start, end):
    """Reorient only the incoming footfalls in the turning root's frame."""
    for side, seq in role.stride.items():
        for i, (begin, land, *values) in enumerate(seq):
            if not start < land < end:
                continue
            sign = 1 if side == "L" else -1
            role.step(
                side,
                begin,
                land,
                0.16 * sign,
                0.225,
                sign * 16,
                rise=values[3] / role.leg,
                point=values[4],
                arc=values[5] / role.leg,
            )
            seq[i] = seq.pop()


def restage(
    tracks,
    rest,
    partners,
    events,
    *,
    start,
    impact,
    release,
    end,
    side="R",
    turn=153.0,
    extension=0.89,
    masses=(77.0, 111.0),
    fps=60,
):
    """Reblock a chest-to-chest finish while keeping the opposite arm free.

    An existing attack score supplies the pelvis windup, facial performance,
    contact, suspension and exit beats. Caller owns the timing and lens.
    Marks, local keys and the actual contact label change together.
    """
    if not (
        start < impact <= release < end and side in ("L", "R") and 0.5 < extension < 1
    ):
        raise ValueError("Invalid pivot window or reach")
    a, b = deepcopy(partners)
    t = tracks["time"]
    if not all(v in t for v in (start, impact, release, end)):
        raise ValueError("Turn boundaries must be on the capture clock")
    ix = np.flatnonzero((t >= start) & (t <= end))
    stamp = t[ix]
    phase = tracks["phase"][ix].copy()
    # A torso bump is often edited on one exposure. Restore the arc of the
    # fist by allowing the windup to advance even under a slow camera clock.
    attack = (stamp < impact) & (stamp >= start)
    phase[attack] = np.maximum(phase[attack], stamp[attack])
    leave = (stamp >= release) & (stamp <= end)
    phase[leave] = stamp[leave]
    hit = next(h for h in events if h["frame"] == impact)
    for cue in events:
        if cue is hit or (impact < cue["frame"] <= release and cue.get("replay")):
            cue.update(striker="A:hand." + side, target="B:back")
            cue.pop("world", None)
    contact = "A:hand." + side
    other = "L" if side == "R" else "R"
    for actor in (a, b):
        if not any(e["at"] == impact for e in actor.beats):
            raise ValueError("Need a shared strike beat")
    # The attacker pivots inside the support footprint instead of closing
    # the last forearm length with the torso.
    for e in a.beats:
        f = e["at"]
        advance = ease((f - start) / (impact - start))
        fade = ease((end - f) / (end - release))
        e["travel"] -= a.sign * a.leg * 0.21 * advance * fade
        if impact <= f <= release:
            e[side] = "@back"
            e["gaze"] = max(12, e["gaze"])
        elif start < f < impact and advance > 0.65:
            e[side] = "guard"
            e["gaze"] = 0.5 * e["twist"]
        elif release < f < end and f < release + 0.32 * (end - release):
            e[side] = "guard"
    # Keep a single anticipation. A second guard key just before the hit
    # collapses the extension into one cut.
    last_load = [e for e in a.beats if start < e["at"] < impact][-2:]
    if len(last_load) == 2 and last_load[0][side] == last_load[1][side] == "guard":
        last_load[-1]["strike_progress"] = (
            (last_load[-1]["at"] - last_load[0]["at"]) / (impact - last_load[0]["at"])
        ) ** 1.35
    # Rotate the receiving ribcage first; hips catch up under it, then step out.
    facing = next(e["pivot"] for e in b.beats if e["at"] >= end)
    for e in b.beats:
        f = e["at"]
        if not start < f < end:
            continue
        u = ease((f - start) / (impact - start))
        out = ease((f - release) / (end - release))
        e["pivot"] = (1 - out) * turn * u + out * facing
        if f < impact:
            e["twist"] = 26 * (1 - u) + 8 * u
            e["gaze"] = e["twist"] - 23 * (1 - u)
        elif f <= release:
            e["twist"] = 6 if f == impact else -3
            e["gaze"] = -13 if f == impact else -28
            e[other] = "open" if f == impact else "fan"
            e[side] = "guard" if f == impact else "flare"
        else:
            e["twist"] *= out
            e["gaze"] = -24 * (1 - out) + out * e["gaze"]
    _plant(a, start, end)
    _plant(b, start, end)
    cfg = [a.setup(), b.setup()]
    # Fit the two-stage spacing to the shoulder and fist instead of translating
    # a posed arm. Keep a small bend reserve for the impact damper.
    beats = [e for e in b.beats if impact <= e["at"] <= release]
    clock = np.array([e["at"] for e in beats], float)
    setup = _setup(rest, **cfg[0], t=clock)
    bones = setup["b"]
    reach = setup["arm"] + np.linalg.norm(
        bones["finger3-1." + side][1] - bones["wrist." + side][1]
    )
    old = np.array([e["travel"] for e in beats])
    for _ in range(3):
        sol = solve_pair(rest, cfg, clock)
        v = sol["B:back"] - sol["A:shoulder." + side]
        radius = reach * (
            extension + 0.022 * ease((clock - impact) / max(1, release - impact))
        )
        error = (
            np.sqrt(np.maximum((radius * 0.6) ** 2, radius**2 - (v[:, 1:] ** 2).sum(1)))
            - a.sign * v[:, 0]
        )
        for e, dx in zip(beats, error):
            e["travel"] += a.sign * dx
        _plant(b, start, end)
    offsets = np.array([e["travel"] for e in beats]) - old
    for e in b.beats:
        f = e["at"]
        if start < f < impact:
            e["travel"] += offsets[0] * ease((f - start) / (impact - start))
        if release < f < end:
            e["travel"] += offsets[-1] * (end - f) / (end - release)
    _plant(b, start, end)
    # Trim the calculation, not the incoming motion. Read the original phase
    # so this operation cannot retime another shot.
    base = solve_pair(rest, cfg, phase)
    response, report = _react(base, stamp, [hit], masses, fps)
    result = solve_pair(
        rest, [dict(x, response=response[k]) for x, k in zip(cfg, "AB")], phase
    )
    for name, values in result.items():
        if name not in tracks:
            if name.endswith(":back"):
                prefix = name[0]
                tracks[name] = tracks[prefix + ":core"] * 2 - tracks[prefix + ":chest"]
            else:
                continue
        tracks[name][ix] = values
        if "_" in name and values.shape[1:] == (4,):
            ch = tracks[name]
            ch[1:] *= np.cumprod(np.where((ch[1:] * ch[:-1]).sum(1) < 0, -1, 1))[
                :, None
            ]
    tracks["phase"][ix] = phase
    i = np.searchsorted(stamp, impact)
    gap = np.linalg.norm(result[contact][i] - result["B:back"][i])
    if gap > 0.03 or report[0]["closing"] <= 0:
        raise ValueError(
            f"Unreachable turning contact ({gap:.4f} m), check pivot and outgoing stance"
        )
    return report[0]
