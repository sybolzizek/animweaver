"""Turn on a shifting upper-back support and intercept successive moving targets."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
from .body_tasks import act, ramp, origins, local_keys
from .partner_motion import _links, arms, legs, unit, mix, rotate, reach
from .hand_arc import _skeleton
from .foreshorten import _world
from .stance import basis, hinge


def phase_at(clock, events, entry, *, step=1):
    """Resolve a winding phase through alternating and repeated foot strikes."""
    t = np.asarray(clock, float)
    instants = np.array([f for f, _ in events], float)
    if not len(events) or np.any(np.diff(instants) <= 0) or entry >= instants[0]:
        raise ValueError("Contacts must follow entry in strictly ascending order")
    if any(foot not in ("L", "R") for _, foot in events) or step not in (-1, 1):
        raise ValueError("Expected L/R contacts and a signed spin direction")
    first = 0 if events[0][1] == "L" else np.pi
    keys = [first - 2 * np.pi, first]
    for (_, previous), (_, foot) in zip(events, events[1:]):
        keys.append(keys[-1] + (2 if foot == previous else 1) * np.pi)
    speed = np.pi / np.median(np.diff(np.r_[entry, instants]))
    end = instants[-1] + np.pi / speed
    curve = PchipInterpolator(
        np.r_[entry, instants, end], keys + [keys[-1] + 0.45 * np.pi]
    )
    return step * curve(np.clip(t, entry, end))


def _toward(src, dest, influence):
    delta = Rotation.from_matrix(dest @ src.transpose(0, 2, 1)).as_rotvec()
    return Rotation.from_rotvec(delta * influence[:, None]).as_matrix() @ src


def layer(take, rest, events, *, enter, support, actor="A", tilt=27.0, direction=1):
    """Layer a rolling scissor onto a planted two-person take.

    events holds (source time, foot, opposing marker). A single projected
    cushion keeps the upswing behind the lower chest before the next impact.
    Positions are in metres. The upper body's support height, leg length and
    reach come from the skeleton. Run before guide and camera baking.
    """
    timeline = np.asarray(take["time"])
    source = np.asarray(take.get("phase", timeline))
    if not enter < support or len(events) < 2 or not 0 <= tilt <= 48:
        raise ValueError("Invalid support or contacts")
    if (
        timeline.ndim != 1
        or timeline.shape != source.shape
        or not np.isfinite([timeline, source]).all()
        or np.any(np.diff(source) <= 0)
        or np.any(np.diff(timeline) <= 0)
        or not all(
            f in timeline
            and f in source
            and np.searchsorted(source, f) == np.searchsorted(timeline, f)
            for f, _, _ in events
        )
    ):
        raise ValueError("Contacts must be shared samples of two monotone clocks")
    ix = np.flatnonzero(source >= enter)
    t = 0.28 * source[ix] + 0.72 * timeline[ix]
    a = actor + ":"
    b = _skeleton(rest)
    R = _world(take, actor, b, ix)
    old = R.copy()
    phi = phase_at(t, [(f, s) for f, s, _ in events], support, step=direction)
    q = ramp(t, enter, support)
    axis = np.array([0.0, 0.0, 1.0])
    target = np.vstack([take[k][np.searchsorted(timeline, f)] for f, _, k in events])
    center = take[a + "hip"][ix].copy()
    forward = np.mean(
        target[:, :2] - center[np.searchsorted(t, [e[0] for e in events]), :2], axis=0
    )
    az = np.arctan2(forward[1], forward[0])
    leg = reach(_links(b, legs, ".L"))
    arm = reach(_links(b, arms, ".L"))
    crotch = 0.5 * (b["upperleg01.L"][1] + b["upperleg01.R"][1])
    # The leg plane is steeper than the rolling shoulders. Thrust comes
    # from the pelvis, with a progressively delayed turn through the spine.
    phase = np.degrees(phi + az)

    def frame(lag, flex):
        return rotate(flex, 0, phase - direction * lag) @ rotate(180)

    names = [
        "root",
        "spine05",
        "spine04",
        "spine03",
        "spine02",
        "spine01",
        "neck01",
        "neck02",
        "neck03",
        "head",
    ]
    for n, lag, bend in zip(
        names,
        (0, 3, 6, 9, 12, 15, 16, 17, 18, 18),
        (28, 32, 36, 41, 46, 50, 59, 66, 72, 79),
    ):
        R[n] = _toward(old[n], frame(lag, bend), q)
    for side in (".L", ".R"):
        R["clavicle" + side] = _toward(old["clavicle" + side], frame(15, 50), q)
    zero = -b["root"][1] - act(R["root"], crotch - b["root"][1])
    relative = origins(b, R, zero)
    # Solve for the lowest safe pelvis from the back, shoulder and skull.
    bottom = np.minimum.reduce(
        [
            relative[k][:, 2] - arm * r
            for k, r in (
                ("upperarm01.L", 0.189),
                ("upperarm01.R", 0.189),
                ("spine01", 0.255),
                ("head", 0.151),
                ("eye.L", 0.133),
                ("eye.R", 0.133),
            )
        ]
    )
    center[:, 2] = np.maximum((1 - q) * center[:, 2] + q * (-bottom), -bottom)
    move = zero + center
    p = {n: v + center for n, v in relative.items()}
    # Let flight trail the shoulders in depth, keeping extension through
    # contact. The bidirectional phase controls the opposite leg as well.
    plane = rotate(0.0, -tilt, np.degrees(az))
    radial = act(plane, np.c_[np.cos(phi), np.sin(phi), np.zeros(len(t))])
    radial = unit(radial)
    hits = np.array([e[0] for e in events])
    reach_delta = []
    for s, j in ((".L", 1.0), (".R", -1.0)):
        chain = _links(b, legs, s)
        hip = p["upperleg01" + s]
        angle = radial * j
        ankle = hip + angle * leg * (0.86 + 0.105 * np.cos(phi) ** 2)[:, None]
        ankle[:, 2] = np.maximum(leg * 0.15, ankle[:, 2])
        for i, (f, foot, mark) in enumerate(events):
            if s[-1] != foot:
                continue
            contact = take[mark][ix]
            centerline = unit(contact - hip)
            stop = contact - 0.185 * leg * centerline
            lower = hits[i - 1] if i else support
            upper = hits[i + 1] if i + 1 < len(hits) else f + (f - lower)
            weight = ramp(t, f - 0.56 * (f - lower), f) * (
                1 - ramp(t, f, f + 0.6 * (upper - f))
            )
            ankle = mix(ankle, stop, weight)
        ankle = mix(take[a + "foot" + s][ix], ankle, q)
        pole = unit(
            mix(
                act(old["root"], [0.45 * j, -1, 0]),
                act(R["root"], [0.11 * j, -1.0, -0.12]),
                q,
            )
        )
        mid, end, u, v = hinge(
            chain, hip, ankle, pole, rest_pole=[0, -1, 0], flex=(0.13, 2.65)
        )
        low = np.maximum(0.0, 0.105 * leg - mid[:, 2]) / leg
        if low.any():
            mid, end, u, v = hinge(
                chain,
                hip,
                ankle,
                unit(pole + low[:, None] * axis * 9),
                rest_pole=[0, -1, 0],
                flex=(0.13, 2.65),
            )
        R["upperleg01" + s], R["lowerleg01" + s] = u, v
        R["foot" + s] = _toward(old["foot" + s], v @ rotate(-38, 0, 8 * j), q)
        for i, (f, foot, mark) in enumerate(events):
            if s[-1] == foot:
                k = np.searchsorted(t, f)
                reach_delta.append((int(f), float(np.linalg.norm(ankle[k] - end[k]))))
        chain = _links(b, arms, s)
        shoulder = p["upperarm01" + s]
        # Brace the two hands on opposite sides of the head. Limit wrist
        # roll in the same frame as the elbow to avoid a broken forearm.
        cross = act(R["spine01"], [j, 0, 0])
        curl = act(R["spine01"], [0.0, -1.0, 0.0])
        goal = shoulder + arm * (cross * 0.43 + curl * 0.32)
        goal[:, 2] = arm * (0.106 + 0.28 * np.maximum(0.0, j * np.sin(phi)) ** 2)
        goal = mix(take[a + "wrist" + s][ix], goal, q)
        goal[:, 2] = np.maximum(goal[:, 2], arm * 0.15)
        # A wrist clamped very close to the shoulder is pushed back through
        # the support plane by the hinge flex limit. Spread it in-plane first.
        planar = goal[:, :2] - shoulder[:, :2]
        span = np.linalg.norm(planar, axis=1)
        spread = np.maximum(arm * 0.32 - span, 0.0)
        goal[:, :2] += spread[:, None] * unit(planar + 1.0e-6 * cross[:, :2])
        pole = unit(
            mix(
                act(old["spine01"], [j * 0.5, 0.4, -1]),
                0.58 * cross + act(R["spine01"], [0, 0, -1.0]),
                q,
            )
        )
        elbow, wrist, u, v = hinge(
            chain, shoulder, goal, pole, rest_pole=[0, 1, 0], flex=(0.12, 2.63)
        )
        low = np.maximum(0.0, 0.10 * arm - elbow[:, 2]) / arm
        if low.any():
            elbow, wrist, u, v = hinge(
                chain,
                shoulder,
                goal,
                unit(pole + low[:, None] * axis * 7),
                rest_pole=[0, 1, 0],
                flex=(0.12, 2.63),
            )
        R["upperarm01" + s] = u
        R["lowerarm01" + s] = v
        R["lowerarm02" + s] = v
        direction0 = b["finger3-1" + s][1] - b["wrist" + s][1]
        edge = b["finger2-1" + s][1] - b["finger5-1" + s][1]
        across = unit(np.cross(cross, axis)) * j
        palm = cross.copy()
        palm[:, 2] = np.maximum(palm[:, 2], -0.14) * ramp(goal[:, 2], 0.11, 0.27)
        hand = basis(unit(palm - 0.09 * axis), across) @ basis(direction0, edge).T
        R["wrist" + s] = _toward(
            old["wrist" + s], hand, np.maximum(q, 1.0 - ramp(goal[:, 2], 0.12, 0.25))
        )
    changed = {k: v for k, v in R.items() if v is not old[k]}
    keys = local_keys(b, R)
    for key in changed:
        channel = take[actor + "_" + key]
        channel[ix] = keys[key]
        channel[1:] *= np.cumprod(
            np.where((channel[1:] * channel[:-1]).sum(1) < 0, -1.0, 1.0)
        )[:, None]
    take[actor + "_move"][ix] = move / rest["scale"]
    final = origins(b, R, move)
    take[a + "matrix"][ix] = R["head"]
    take[a + "hip"][ix] = center
    eye = (final["eye.L"] + final["eye.R"]) / 2
    for name, value in (
        ("eyes", eye),
        ("chin", eye + act(R["head"], [0, -0.024 * arm, -0.152 * arm])),
        ("brow", eye + act(R["head"], [0, -0.04 * arm, 0.064 * arm])),
        ("temple", eye + act(R["head"], [0, -0.028 * arm, 0])),
        ("back", final["spine01"] + act(R["spine01"], [0, 0.11 * arm, -0.062 * arm])),
        ("neck", final["neck02"]),
        ("core", final["spine01"]),
        ("chest", final["spine01"] + act(R["spine01"], [0, -0.32 * arm, 0.09 * arm])),
        ("ribs", final["spine02"] + act(R["spine01"], [0, -0.29 * arm, 0.02 * arm])),
    ):
        if a + name in take:
            take[a + name][ix] = value
    for side in (".L", ".R"):
        for label, key in (
            ("foot", "foot"),
            ("knee", "lowerleg01"),
            ("shoulder", "upperarm01"),
            ("elbow", "lowerarm01"),
            ("wrist", "wrist"),
            ("hand", "finger3-1"),
        ):
            take[a + label + side][ix] = final[key + side]
    return sorted(reach_delta)
