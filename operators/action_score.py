"""Compile sparse transfers and tool strikes to the existing full-body solver."""

from dataclasses import dataclass
import numpy as np
from .mh_core import read_core
from .timed_goals import Goal, wrap_tracks, motion_event
from .tool_path import carry_path
from .intent import ease


@dataclass(frozen=True)
class Via:
    region: str
    hand: str


@dataclass(frozen=True)
class Strike:
    target: tuple
    turn: float
    end: int = -1
    speed: float | None = None


def allocate(costs, duration, fps=24):
    """Allocate whole frames with per-event minima and largest-remainder rounding."""
    minimum, weights = np.asarray(costs, float).T
    if (
        not np.isfinite([duration, *minimum, *weights]).all()
        or min(weights) <= 0
        or min(minimum) < 0
        or fps <= 0
    ):
        raise ValueError("invalid event cost")
    base = np.maximum(1, np.ceil(minimum * fps)).astype(int)
    extra = round(duration * fps) - base.sum()
    if extra < 0:
        raise ValueError(f"need at least {base.sum() / fps:.3f}s for these contacts")
    share = weights * extra / weights.sum()
    frames = base + np.floor(share).astype(int)
    idx = np.argsort(-(share % 1), kind="stable")
    frames[idx[: round(duration * fps) - frames.sum()]] += 1
    return np.r_[0, np.cumsum(frames)] / fps


def route(events, arm, length, mass):
    """Choose signed tangent arcs from the holding side, then budget for inertia."""
    bearing = 0.0
    parts = []
    load = np.sqrt(mass / 2.4) * length / 1.86
    for i, event in enumerate(events):
        if isinstance(event, Via):
            if event.hand not in ("L", "R") or event.region not in ("front", "behind"):
                raise ValueError("expected front/behind and L/R")
            if (event.region == "front") == bool(np.cos(bearing) > 0):
                raise ValueError("already in this region")
            side = 1 if event.hand == "L" else -1
            delta = np.pi * side * np.sign(np.cos(bearing))
            # A catch already provides a double-support interval for the next release.
            if not parts:
                parts.append(("release", event, bearing, bearing, (0.25, 0.35)))
            parts.append(
                (
                    "travel",
                    event,
                    bearing,
                    bearing + delta,
                    (0.88, abs(delta) * arm * 0.7 * np.sqrt(load)),
                )
            )
            bearing += delta
            parts.append(("catch", event, bearing, bearing, (0.17, 0.065)))
        elif isinstance(event, Strike):
            if (
                abs(np.sin(bearing / 2)) > 0.01
                or i != len(events) - 1
                or event.end not in (-1, 1)
                or not 0 < abs(event.turn) <= 180
            ):
                raise ValueError("finish in front for a terminal strike")
            effort = load * abs(np.deg2rad(event.turn))
            for name, cost in [
                ("wind", (0.46, 0.24 * effort)),
                ("drive", (0.38, 0.115 * effort)),
                ("brake", (0.26, 0.09 * effort)),
                ("recover", (0.62, 0.32 * effort)),
            ]:
                parts.append((name, event, bearing, bearing, cost))
        else:
            raise TypeError("expected Via or Strike")
    if not parts:
        raise ValueError("empty sequence")
    return parts


def compile_score(core, targets, events, *, duration, length=1.86, mass=2.4):
    if min(length, mass) <= 0:
        raise ValueError("invalid tool")
    p, _, b, _ = read_core(core, targets)

    def joint(k):
        return b[k + ".L"][1]

    hip = joint("upperleg01")[2]
    scale = hip / 0.85
    arm = np.linalg.norm(
        np.diff([joint(k) for k in ("upperarm01", "lowerarm01", "wrist")], axis=0),
        axis=1,
    ).sum()
    shoulder = joint("upperarm01")
    waist = p[
        (abs(p[:, 2] - hip - 0.15 * scale) < 0.05 * scale)
        & (abs(p[:, 0]) < shoulder[0])
    ]
    width = shoulder[0]
    back = max(0.53 * arm, np.quantile(waist[:, 1], 0.98) + 0.13 * scale)
    front = 0.72 * arm
    parts = route(events, arm, length, mass)
    edges = allocate([x[-1] for x in parts], duration)
    seq = []
    windows = []
    goals = []
    steps = []
    active = {0: 0.0, 1: 0.0}
    for i, (name, event, start, end, _) in enumerate(parts):
        a, h = edges[i : i + 2]
        if name == "travel":
            j = int(event.hand == "L")
            windows.append((j, active.pop(j), a))
            active[j] = h
            goals.append(
                Goal(
                    "tool",
                    h,
                    edges[i + 2],
                    [
                        0,
                        back if event.region == "behind" else -front,
                        (0.30 if event.region == "behind" else 0.6) * arm,
                    ],
                    relative="pelvis",
                    tolerance=0.05,
                )
            )
        n = max(2, int(np.ceil((h - a) * 8)))
        for k in range(n):
            u = k / n
            seq.append((a + (h - a) * u, start + (end - start) * ease(u)))
    seq.append((edges[-1], parts[-1][3]))
    windows.extend((j, x, edges[-1]) for j, x in active.items())
    t, angle = np.array(seq).T
    orbit, grips = wrap_tracks(t, angle, windows, spacing=max(0.2, width * 1.87))
    # Elliptic torso support plus clearance for elbows and the gripping hand.
    lateral = np.sin(angle)
    depth = np.cos(angle)
    reach = (
        front * np.maximum(depth, 0) ** 2
        + back * np.minimum(depth, 0) ** 2
        + (width + 0.45 * arm) * lateral**2
    )
    height = arm * (0.3 + 0.30 * np.maximum(depth, 0) ** 2)
    yaw = 0.42 * np.sin(angle)
    offset = 0.36 * width * lateral
    forward = np.zeros_like(t)
    depression = 0.08 * hip + 0.08 * hip * lateral**2
    pitch = 0.12 + 0.05 * abs(lateral)
    roll = -0.07 * lateral
    az = np.zeros_like(t)
    el = 0.13 * lateral
    if isinstance(events[-1], Strike):
        event = events[-1]
        g = np.asarray(event.target, float)
        if g.shape != (3,) or not np.isfinite(g).all():
            raise ValueError("invalid target")
        wind, launch, hit, brake, done = edges[-5:]
        turn = np.deg2rad(event.turn)
        side = np.sign(turn)
        direction = g[:2] / max(1e-6, np.linalg.norm(g[:2]))
        extension = 0.89 * arm
        advance = np.clip(
            np.linalg.norm(g[:2]) - np.hypot(length / 2, extension), 0, 0.39 * hip
        )
        landing = advance * direction
        attack_yaw = np.arctan2(direction[0], -direction[1]) - np.arctan2(
            event.end * length / 2, extension
        )
        attack_yaw = np.arctan2(np.sin(attack_yaw), np.cos(attack_yaw))
        follow = np.clip(turn * 0.14, -0.42, 0.42)
        velocity = None
        if event.speed is not None:
            if not np.isfinite(event.speed) or event.speed < 0:
                raise ValueError("invalid endpoint speed")
            tangent = g[:2] - landing
            radius = np.linalg.norm(tangent)
            if radius < 1e-5:
                raise ValueError("undefined sweep tangent")
            velocity = (
                side * event.speed * np.array([-tangent[1], tangent[0], 0]) / radius
            )
            # Reserve braking distance using the mean angular velocity on exit.
            follow = side * min(
                abs(turn) * 0.48, 0.5 * (brake - hit) * event.speed / radius
            )
        windup = attack_yaw + follow - turn

        def blend(a, b):
            return ease((t - a) / (b - a))

        coil = blend(wind, launch)
        # Put the requested heading at impact, reserving the remaining arc for braking.
        from scipy.interpolate import PchipInterpolator

        swing = PchipInterpolator(
            [wind, launch, hit, brake, done], [0, 0, 1 - follow / turn, 1, 1]
        )(np.clip(t, wind, done))
        rebound = blend(brake, done)
        impact = blend(wind, hit) * (1 - rebound)
        yaw += windup * coil + turn * swing - (attack_yaw + follow) * 0.56 * rebound
        az += 0.12 * turn * (swing - coil)
        el += side * 0.20 * (coil - swing)
        reach += (extension - front) * impact
        height += (g[2] - hip + 0.18 * hip - 0.6 * arm) * impact
        shift = blend(launch, hit)
        offset += landing[0] * shift - 0.45 * width * side * (coil - shift)
        forward += landing[1] * shift
        depression += hip * (0.10 * impact + 0.04 * (coil - shift))
        pitch += 0.095 * impact
        lead = int(side < 0)
        stride = landing + np.array([side * width * 0.74, 0])
        steps.extend(
            [
                (lead, wind, launch, stride, attack_yaw * 0.7),
                (
                    1 - lead,
                    brake,
                    brake + 0.68 * (done - brake),
                    landing * 0.8,
                    attack_yaw * 0.47,
                ),
            ]
        )
        goals.extend(
            motion_event("tip" if event.end == 1 else "butt", hit, g, velocity=velocity)
        )
    goals.append(
        Goal("tool", 0.0, edges[-1], min(back, 0.24 * scale), "clearance", "pelvis")
    )
    q = np.column_stack(
        (
            offset,
            forward,
            -depression / scale,
            yaw,
            pitch,
            roll,
            reach / scale,
            height / scale,
            az,
            el,
        )
    )
    travel = [
        h - a for (name, *_), a, h in zip(parts, edges, edges[1:]) if name == "travel"
    ]
    return dict(
        times=t,
        controls=q,
        orbit=orbit,
        windows=windows,
        grip_fade=min(0.19, 0.19 * min(travel)) if travel else 0.12,
        grip_track=grips,
        steps=steps,
        goals=goals,
        tip_event=(hit, event.end, g, min(hit - launch, brake - hit))
        if isinstance(events[-1], Strike)
        else None,
        length=length,
        mass=mass,
    ), [(r[0], a, h) for r, a, h in zip(parts, edges, edges[1:])]


def perform(core, targets, events, **options):
    recipe, timeline = compile_score(core, targets, events, **options)
    take = carry_path(core, targets, **recipe)
    return take, timeline


def shared_grip_intervals(take):
    """Contiguous windows of two fully closed hands, inclusive zero-based indices."""
    ids = np.flatnonzero((take["close.L"] >= 1 - 1e-8) & (take["close.R"] >= 1 - 1e-8))
    return [
        (int(chunk[0]), int(chunk[-1]))
        for chunk in np.split(ids, np.where(np.diff(ids) > 1)[0] + 1)
        if len(chunk)
    ]
