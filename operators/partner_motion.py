"""Metric two-actor blocking. Compile timed anatomical contacts into FK channels.
Z up, local -Y facing. The floor, hand pads and stride come from the actors.
"""

import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import PchipInterpolator
from .body_tasks import act, origins, local_keys
from .stance import basis, hinge
from .paired_motion import shared_anchor
from .intent import ease


def rotate(pitch=0, roll=0, yaw=0):
    return Rot.from_euler(
        "ZYX", np.stack(np.broadcast_arrays(yaw, roll, pitch), -1), degrees=True
    ).as_matrix()


def length(v):
    return np.linalg.norm(v, axis=-1, keepdims=True)


def unit(v):
    return v / np.maximum(1e-8, length(v))


def mix(a, b, t):
    return a + (b - a) * t[..., None]


def interp(events, t, keys):
    return PchipInterpolator(
        [e["at"] for e in events],
        np.array([[e[k] for k in keys] for e in events], float),
    )(np.clip(t, events[0]["at"], events[-1]["at"])).T


def _links(b, k, side):
    return np.array([b[n + side][1] for n in k])


legs = ("upperleg01", "lowerleg01", "foot")
arms = ("upperarm01", "lowerarm01", "wrist")


def reach(chain):
    return length(np.diff(chain, axis=0)).sum()


def _setup(data, events, t, face, scale, floor, tracks, response=None):
    factor = data["scale"] * scale
    b = {
        k: (v[0], np.array(v[1]) * factor, np.array(v[2]) * factor)
        for k, v in data["bones"].items()
    }
    x, y, load, twist, pitch, tilt, look, nod, bank, air = interp(
        events, t, "travel lane load twist bend side gaze nod roll lift".split()
    )
    if response is not None:
        delta = np.asarray(response, float)
        if delta.shape != (10, len(t)) or not np.isfinite(delta).all():
            raise ValueError("Expected ten finite response tracks on the pose clock")
        x, y, load, twist, pitch, tilt, look, nod, bank, air = (
            np.array([x, y, load, twist, pitch, tilt, look, nod, bank, air]) + delta
        )
    facing = np.full(len(t), 90.0 * face)
    if any(e.get("pivot", 0) for e in events):
        facing += interp(
            [dict(at=e["at"], pivot=e.get("pivot", 0)) for e in events], t, ["pivot"]
        )[0]
    full = facing + twist
    absolute = rotate(yaw=facing)
    crotch = (b["upperleg01.L"][1] + b["upperleg01.R"][1]) * 0.5
    L = reach(_links(b, legs, ".L"))
    arm = reach(_links(b, arms, ".L"))
    h0 = b["foot.L"][1][2] + floor
    trunk = np.clip((np.abs(pitch) - 35) / 45, 0, 1)
    pelvis = rotate(pitch * (0.22 + 0.68 * trunk), tilt * 0.66, facing + 0.55 * twist)
    H = rotate(nod, bank, facing + look)
    R = {"root": pelvis}
    for i, n in enumerate(("spine05", "spine04", "spine03", "spine02", "spine01"), 1):
        j = i / 5
        R[n] = rotate(
            pitch * (j + (1 - j) * (0.22 + 0.68 * trunk)),
            tilt * (0.66 + 0.34 * j),
            facing + twist * (0.55 + 0.45 * j),
        )
    C = R["spine01"]
    for n, k in [("neck01", 0.32), ("neck02", 0.56), ("neck03", 0.75), ("head", 1.0)]:
        R[n] = rotate(
            pitch + (nod - pitch) * k,
            tilt + (bank - tilt) * k,
            full + (look - twist) * k,
        )
    hip = np.c_[x, y, h0 + L * (0.962 - load) + air]
    feet = {}
    for suffix, j in [(".L", 1), (".R", -1)]:
        steps = tracks[suffix[-1]]
        # Absolute plants. Only move the ankle during an explicit swing interval.
        pos = np.zeros((len(t), 5))
        prev = np.zeros(5)
        for start, end, along, across, toe, elev, slope, arc in steps:
            dst = np.array([along, across, toe, elev, slope])
            phase = ease((t - start) / max(0.01, end - start))
            pos += phase[:, None] * (dst - prev)
            pos[:, 3] += 4 * arc * phase * (1 - phase)
            prev = dst
        along, across, turn, h, rise = pos.T
        F = rotate(rise, 0, facing + turn)
        ankle = np.c_[along, across, h0 + h]
        rel = act(pelvis, b["upperleg01" + suffix][1] - crotch)
        legal = (
            h0
            + h
            + np.sqrt(
                np.maximum(
                    0.001, (L * 0.996) ** 2 - ((hip + rel - ankle)[:, :2] ** 2).sum(1)
                )
            )
            - rel[:, 2]
        )
        hip[:, 2] = np.where(
            ((h < 0.025) & (air < 0.015)) & (legal > 0.38),
            np.minimum(legal, hip[:, 2]),
            hip[:, 2],
        )
        feet[suffix] = (ankle, F)
    move = hip - b["root"][1] - act(pelvis, crotch - b["root"][1])
    for s, j in [(".L", 1), (".R", -1)]:
        target, F = feet[s]
        ch = _links(b, legs, s)
        start = hip + act(pelvis, ch[0] - crotch)
        pole = act(absolute, np.array([j * 0.46, -1, 0.03])) + act(
            pelvis, [j * 0.15, -0.48, 0.06]
        )
        mid, end, R["upperleg01" + s], R["lowerleg01" + s] = hinge(
            ch, start, target, pole, rest_pole=[0, -1, 0], flex=(0.032, 2.62)
        )
        R["foot" + s] = F
    p = origins(b, R, move)
    eyes = (p["eye.L"] + p["eye.R"]) / 2
    chest = p["spine01"] + act(C, [0, -arm * 0.32, 0.09 * arm])
    center = p["spine01"] + act(C, [0, -arm * 0.13, 0])
    mark = {
        "eyes": eyes,
        "chin": eyes + act(H, [0, -arm * 0.024, -arm * 0.152]),
        "brow": eyes + act(H, [0, -arm * 0.04, 0.064 * arm]),
        "neck": p["neck02"] + act(H, [0, -arm * 0.147, 0]),
        "chest": chest,
        "back": p["spine01"] + act(C, [0, arm * 0.11, -arm * 0.062]),
        "core": center,
        "hip": hip,
        "ribs": p["spine02"] + act(C, [0, -arm * 0.29, 0.02 * arm]),
        "temple": eyes + act(H, [0, -arm * 0.028, 0]),
    }
    for s in (".L", ".R"):
        mark["knee" + s] = p["lowerleg01" + s]
        mark["foot" + s] = p["foot" + s]
        mark["shoulder" + s] = p["upperarm01" + s]
    return dict(
        b=b,
        scale=factor,
        events=events,
        base=absolute,
        R=R,
        move=move,
        p=p,
        arm=arm,
        mark=mark,
        unit=arm / L,
    )


def _target(token, side, a, other):
    """Resolve a task relative to the shoulders, the skull or an opponent's surface."""
    j = 1 if side == ".L" else -1
    ref = a["mark"]
    opp = other["mark"]
    A = a["arm"]
    C = a["R"]["spine01"]
    H = a["R"]["head"]
    B = a["base"]
    S = ref["shoulder" + side]
    if token.startswith("@"):
        name = token[1:]
        hit = opp[name]
        if name == "back":
            # The arm is often side-on during a turning strike. Leave the
            # wrist on the rear normal until the clavicle has been solved.
            return hit + act(other["R"]["spine01"], [0, A * 0.23, 0]), 0.96, 0.51, 0.0
        return hit - act(B, [0, -0.18 * A, 0]), 1.0, 0.96, 0.0
    if token.startswith("&"):
        # A curled palm comes over a rounded surface.
        name = token[1:]
        hit = opp[name] + act(other["R"]["head"], [-j * 0.18 * A, 0.0, 0.0])
        return hit - act(B, [0, -0.19 * A, 0.055 * A]), 0.47, 0.76, 0.35
    if token.startswith("="):
        limb = token[1:]
        peer = other["mark"]["shoulder." + limb]
        mid = 0.5 * (S + peer)
        return mid + act(B, [0, 0.135 * A, 0.08 * A]), 0.22, 0.68, 0.32

    def aim(origin, axes, across, forward, up, clench, extend=0, open_palm=0):
        return (
            origin + act(axes, [j * across * A, -forward * A, up * A]),
            clench,
            extend,
            open_palm,
        )

    if token == "jaw":
        return aim(ref["chin"], H, 0.235, 0.22, 0.025, 0.80)
    if token == "frame":
        return aim(ref["eyes"], H, 0.37, 0.32, -0.22, 0.31, 0.23, 0.36)
    if token in ("invite", "offer"):
        # A non-contact open palm can extend through a kneeling partner's
        # head even if the wrist itself is clear. Detour outside their head
        # and neck envelope before solving the elbow. Grabs retain their locks.
        task = (
            aim(S, B, -0.23, 0.91, 0.02, 0.22, 0.81, 0.98)
            if token == "invite"
            else aim(S, B, -0.25, 0.75, -0.07, 0.285, 0.74, 1.0)
        )
        goal = task[0]
        lateral = act(B, [-j, 0, 0])
        for anchor in (opp["eyes"], opp["neck"]):
            ray = goal - S
            u = np.clip(
                np.sum((anchor - S) * ray, axis=1)
                / np.maximum(1e-7, np.sum(ray * ray, axis=1)),
                0.22,
                1.18,
            )
            gap = S + ray * u[:, None] - anchor
            desired = 0.32 * other["arm"]
            clearance = np.maximum(0.0, desired - length(gap)[:, 0])
            bias = unit(lateral + 0.3 * unit(gap))
            goal += bias * np.minimum(0.37 * A, clearance / u)[:, None]
        return task
    if token == "fan":
        return aim(S, C, 0.86, 0.35, -0.02, 0.16, 0.02, 0.9)
    if token == "cross":
        return aim(S, C, -1.0, 0.47, 0.07, 0.22, 0.0, 0.63)
    if token == "open":
        return aim(S, C, 0.34, 0.23, 0.17, 0.25, 0.1, 0.68)
    if token == "sink":
        return aim(S, C, 0.35, -0.09, -0.89, 0.14, 0.02, 0.67)
    if token == "post":
        # Plant below the moving shoulder, not relative to the bent pelvis.
        target = aim(S, B, 0.13, 0.06, 0, 0.12, 0.08, 0.96)
        target[0][:, 2] = 0
        return target
    if token == "drape":
        return aim(S, C, 0.27, 0.015, -0.92, 0.28, 0, 0.34)
    if token == "ear":
        return aim(ref["eyes"], H, 0.235, 0.052, -0.035, 0.26, 0.15, 0.45)
    if token == "comb":
        return aim(ref["eyes"], H, 0.236, -0.17, 0.16, 0.23, 0, 0.45)
    if token == "guard":
        return aim(S, C, -0.1, 0.48, -0.06, 0.9, 0.1)
    if token == "cover":
        return aim(ref["eyes"], H, 0.18, 0.23, -0.1, 0.86)
    if token == "rib":
        return aim(S, C, -0.08, 0.285, -0.48, 0.93)
    if token == "load":
        return aim(S, C, 0.16, 0.025, -0.43, 0.95)
    if token == "pull":
        return aim(S, C, 0.23, -0.22, -0.665, 0.8)
    if token == "flare":
        return aim(S, C, 0.65, -0.46, -0.49, 0.27, 0.08, 0.6)
    if token == "reach":
        return aim(S, B, -0.145, 0.975, -0.02, 0.13, 0.88, 1)
    if token == "hook":
        return aim(S, B, -0.57, 0.70, 0.09, 0.91, 0.65)
    if token == "across":
        return aim(S, C, -0.63, 0.39, 0.04, 0.77, 0.42)
    if token == "arc":
        return aim(S, C, 0.68, 0.32, 0.55, 0.34, 0.26, 0.38)
    if token == "deflect":
        return aim(S, C, 0.28, 0.62, 0.34, 0.38, 0.23, 0.52)
    if token == "trail":
        return aim(S, C, 0.68, -0.26, 0.055, 0.21, 0.28, 0.81)
    if token == "idle":
        return aim(S, C, 0.19, 0.13, -0.91, 0.35)
    if token == "floor":
        return aim(ref["hip"], B, 0.48, 0.48, -0.50, 0.17, 0.2, 0.8)
    if token == "hurl":
        return aim(S, C, 0.48, -0.16, 0.78, 0.22, 0.1, 0.75)
    raise ValueError(token)


def _arms(a, o, t):
    b, R = a["b"], a["R"]
    count = len(t)
    for side, j in [(".L", 1), (".R", -1)]:
        events = a["events"]
        targets = [_target(e[side[-1]], side, a, o) for e in events]
        times = np.array([e["at"] for e in events])
        i = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2)
        wt = ease((t - times[i]) / (times[i + 1] - times[i]))

        def gather(k):
            values = np.stack([m[k] for m in targets])
            if k:
                return (1 - wt) * values[i] + wt * values[i + 1]
            r = np.arange(count)
            return mix(values[i, r], values[i + 1, r], wt)

        goal = gather(0)
        goal[:, 2] = np.maximum(goal[:, 2], a["arm"] * 0.14)
        if side in a.get("shared", {}):
            w, dest = a["shared"][side]
            goal = mix(goal, dest, w)
        flex, ext, palm = map(gather, (1, 2, 3))
        shoulder = a["mark"]["shoulder" + side]
        C = R["spine01"]
        # Protraction around the clavicle pivot when reaching.
        P = C @ rotate(0, -j * 5 * ext, -j * 19 * ext)
        R["clavicle" + side] = P
        pivot = a["p"]["clavicle" + side]
        shoulder = pivot + act(P, b["upperarm01" + side][1] - b["clavicle" + side][1])
        a["mark"]["shoulder" + side] = shoulder
        chain = _links(b, arms, side)
        pole = act(C, [j * 0.62, 0.46, -0.91]) + act(a["base"], [0.19 * j, 0.21, -0.18])
        rear = np.array([e[side[-1]] == "@back" for e in events], float)
        for key in np.flatnonzero(rear):
            if key and not rear[key - 1]:
                rear[key - 1] = np.clip(events[key - 1].get("strike_progress", 0), 0, 1)
        lock = (1 - wt) * rear[i] + wt * rear[i + 1]
        if rear.any():
            # The elbow leads outward in a turning punch. Keep the chamber
            # clear of the ribcage instead of dropping it below the fist.
            pole = mix(pole, act(C, [j * 0.44, 0.87, -0.31]), lock)
            # Solve through to the striking knuckles. A virtual extension of
            # the ulna sets the wrist on the fist axis even during a pivot.
            palm_len = np.linalg.norm(b["finger3-1" + side][1] - chain[2])
            long_chain = chain.copy()
            long_chain[2] += unit(chain[2] - chain[1]) * palm_len
            shield = o["mark"]["back"]
            elbow, knuckle, _, _ = hinge(
                long_chain,
                shoulder,
                shield,
                pole,
                rest_pole=[0, 1, 0],
                flex=(0.15, 2.54),
            )
            goal = mix(goal, knuckle - palm_len * unit(knuckle - elbow), lock)
        mid, end, U, F = hinge(
            chain, shoulder, goal, pole, rest_pole=[0, 1, 0], flex=(0.108, 2.57)
        )
        R["upperarm01" + side] = U
        R["lowerarm01" + side] = F
        axis = unit(end - mid)
        base = a["base"]
        pointing = unit(mix(axis, act(base, [0, -1, 0.08]), 0.66 * ext * (1 - lock)))
        axis2 = act(
            C,
            np.stack(
                [j * (0.24 + 0.67 * palm), -0.42 * (1 - ext), 0.93 - 0.64 * palm],
                axis=1,
            ),
        )
        # Keep the radial edge close to an anatomical orientation and distribute twist.
        dir0 = b["finger3-1" + side][1] - b["wrist" + side][1]
        edge = b["finger2-1" + side][1] - b["finger5-1" + side][1]
        # A planted palm rolls onto its heel before it bears load. Constrain
        # the finger direction with the measured hand length and floor plane.
        height = end[:, 2]
        low = ease(
            ((a["arm"] * 0.14 + np.linalg.norm(dir0)) - height) / np.linalg.norm(dir0)
        )
        if np.any(low):
            flat = act(base, [j * 0.22, -1.0, -0.23])
            pointing = unit(mix(pointing, flat, low))
            axis2 = unit(mix(axis2, act(base, [-j, -0.2, 0.0]), low))
        goalR = basis(pointing, axis2) @ basis(dir0, edge).T
        twist = Rot.from_matrix(goalR @ F.transpose(0, 2, 1)).as_rotvec()
        turn = axis * np.sum(axis * twist, axis=1, keepdims=True)
        R["lowerarm02" + side] = Rot.from_rotvec(turn * 0.49).as_matrix() @ F
        R["wrist" + side] = goalR
        a["mark"]["hand" + side] = end + act(goalR, dir0)
        a["mark"]["elbow" + side] = mid
        a["mark"]["wrist" + side] = end
        across = basis(dir0, edge)[:, 1]
        for digit in range(2, 6):
            current = goalR
            for joint, k in enumerate((1.18, 1.48, 0.95), 1):
                angle = -j * k * (flex * (0.92 + 0.028 * (digit - 2)) + 0.05)
                current = current @ Rot.from_rotvec(angle[:, None] * across).as_matrix()
                R[f"finger{digit}-{joint}" + side] = current


def sweep_contact(actor, other, t, foot, target, start, contact, end):
    """Intercept a moving shin at the outside edge of the striking foot."""
    side = "." + foot
    limb = "." + target
    b, R, p = actor["b"], actor["R"], actor["p"]
    chain = _links(b, legs, side)
    w = ease((t - start) / (contact - start)) * ease((end - t) / (end - contact))
    start = p["upperleg01" + side]
    ankle = other["mark"]["foot" + limb]
    shin = other["mark"]["knee" + limb]
    hit = mix(ankle, shin, np.full(len(t), 0.18))
    pad = act(R["foot" + side], [0, -0.075, 0])
    goal = hit - pad + unit(start - hit) * 0.086
    pole = act(actor["base"], [0.46 if foot == "L" else -0.46, -1, 0.03]) + act(
        R["root"], [0.15 if foot == "L" else -0.15, -0.48, 0.06]
    )
    m, e, u, v = hinge(
        chain,
        start,
        mix(p["foot" + side], goal, w),
        pole,
        rest_pole=[0, -1, 0],
        flex=(0.032, 2.62),
    )
    R["upperleg01" + side] = u
    R["lowerleg01" + side] = v
    actor["mark"]["foot" + side] = e
    actor["mark"]["knee" + side] = m


def separate(a, b):
    """Resolve overlapping cranial envelopes before authoring the arm contacts."""
    from scipy.ndimage import maximum_filter1d, gaussian_filter1d

    def cranium(actor):
        return actor["mark"]["eyes"] + act(
            actor["R"]["head"], [0, 0.15 * actor["arm"], 0]
        )

    d = cranium(b) - cranium(a)
    gap = (a["arm"] + b["arm"]) * 0.205
    axis = act(a["base"], [0, -1, 0])
    along = (axis * d).sum(1)
    depth = np.sqrt(np.maximum(0, gap**2 - ((d - axis * along[:, None]) ** 2).sum(1)))
    need = np.where(depth > 0, np.maximum(0, depth - along), 0)
    need = np.maximum(need, gaussian_filter1d(maximum_filter1d(need, 5), 2))
    for actor, sign in ((a, -1), (b, 1)):
        adjust = axis * (0.50 * sign * need[:, None])
        actor["move"] += adjust
        for v in actor["mark"].values():
            v += adjust
        for s, j in [(".L", 1), (".R", -1)]:
            m = actor["mark"]
            R = actor["R"]
            chain = _links(actor["b"], legs, s)
            pole = act(actor["base"], [j * 0.46, -1, 0.03]) + act(
                R["root"], [j * 0.15, -0.48, 0.06]
            )
            mid, end, R["upperleg01" + s], R["lowerleg01" + s] = hinge(
                chain,
                actor["p"]["upperleg01" + s] + adjust,
                m["foot" + s] - adjust,
                pole,
                rest_pole=[0, -1, 0],
                flex=(0.032, 2.62),
            )
            m["foot" + s] = end
            m["knee" + s] = mid
            actor["p"]["clavicle" + s] += adjust


def solve_pair(data, roles, t, *, sweeps=()):
    t = np.asarray(t, float)
    a, b = (_setup(data, t=t, **m) for m in roles)
    separate(a, b)
    coupled_hands(a, b, t)
    for role, foot, target, start, contact, end in sweeps:
        lead, other = (a, b) if role == "A" else (b, a)
        sweep_contact(lead, other, t, foot, target, start, contact, end)
    result = {}
    for name, actor, other in [("A", a, b), ("B", b, a)]:
        _arms(actor, other, t)
        for bone, v in local_keys(actor["b"], actor["R"]).items():
            result[name + "_" + bone] = v
        result[name + "_move"] = actor["move"] / actor["scale"]
        for mark, p in actor["mark"].items():
            result[name + ":" + mark] = p
        result[name + ":matrix"] = actor["R"]["head"]
    return result


class Partner:
    """Author support changes as arrivals under or ahead of the hip, in leg lengths."""

    def __init__(self, data, face, scale=1.0, sole=0.0):
        self.scale = scale
        self.sole = sole
        self.sign = face
        self.leg = (
            reach(np.array([data["bones"][k + ".L"][1] for k in legs]))
            * scale
            * data["scale"]
        )
        self.stride = {"L": [], "R": []}
        self.beats = []

    def beat(
        self,
        at,
        travel,
        hands,
        *,
        load=0.10,
        twist=0,
        lean=0,
        side=0,
        look=None,
        nod=None,
        bank=None,
        lane=0,
        lift=0,
        pivot=0,
    ):
        left, right = hands.split()
        self.beats.append(
            dict(
                at=at,
                travel=travel,
                lane=lane,
                load=load,
                twist=twist,
                bend=lean,
                side=side,
                gaze=twist * 0.29 if look is None else look,
                nod=lean * 0.54 if nod is None else nod,
                roll=side * 0.53 if bank is None else bank,
                lift=lift,
                pivot=pivot,
                L=left,
                R=right,
            )
        )

    def step(
        self,
        foot,
        start,
        land,
        lead,
        width=0.23,
        turn=None,
        *,
        rise=0.0,
        arc=0.055,
        point=0,
        around=None,
    ):
        x, lane, pivot = interp(
            self.beats, np.array([land]), ("travel", "lane", "pivot")
        )[:, 0]
        if around is not None:
            x = around
        j = 1 if foot == "L" else -1
        s = self.sign
        a = np.radians(pivot)
        ahead = lead * np.cos(a) - j * width * np.sin(a)
        lateral = lead * np.sin(a) + j * width * np.cos(a)
        self.stride[foot].append(
            (
                start,
                land,
                x + s * self.leg * ahead,
                lane + s * self.leg * lateral,
                turn if turn is not None else j * 14.0,
                rise * self.leg,
                point,
                arc * self.leg,
            )
        )

    def base(self, lead=0.27, width=0.23):
        t = self.beats[0]["at"]
        for j, foot in enumerate("LR"):
            self.step(foot, t - 2, t - 1, lead * (-1) ** j, width, arc=0)

    def setup(self):
        return dict(
            events=self.beats,
            tracks=self.stride,
            face=self.sign,
            scale=self.scale,
            floor=self.sole,
        )


def coupled_hands(a, b, t):
    for side in (".L", ".R"):
        suffix = side[-1]
        times = np.array([e["at"] for e in a["events"]])
        for other in (".L", ".R"):
            hit = np.array([int(e[suffix] == "=" + other[-1]) for e in a["events"]])
            if not np.any(hit):
                continue
            w = PchipInterpolator(times, hit)(t)
            for i in np.flatnonzero(w > 1.0e-4):
                origins = np.array(
                    [a["mark"]["shoulder" + side][i], b["mark"]["shoulder" + other][i]]
                )
                offsets = np.array(
                    [
                        a["base"][i] @ [0, a["arm"] * 0.15, 0],
                        b["base"][i] @ [0, b["arm"] * 0.15, 0],
                    ]
                )
                desired = origins.mean(0) + [0.0, 0.0, a["arm"] * 0.11]
                pos, _ = shared_anchor(
                    desired, origins, [a["arm"] * 0.97, b["arm"] * 0.97], offsets
                )
                for actor, k, off in [(a, side, offsets[0]), (b, other, offsets[1])]:
                    pair = actor.setdefault("shared", {}).setdefault(
                        k, (np.zeros_like(t), np.zeros((len(t), 3)))
                    )
                    pair[0][i] = w[i]
                    pair[1][i] = pos + off
