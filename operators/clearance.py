import numpy as np
from .mh_core import read_core
from .mocap import retarget, windows, sole_offsets
from .body_tasks import regional, local_keys, act, prepare, curl
from .stance import hinge


def walking(core, targets, p, r):
    skin, _, b, w = read_core(core, targets)

    def chain(*keys):
        return np.array([[b[k + "." + s][1] for k in keys] for s in "LR"])

    rest = dict(
        skin=skin,
        legs=chain("upperleg01", "lowerleg01", "foot", "toe2-1"),
        arms=chain("clavicle", "upperarm01", "lowerarm01", "wrist"),
        hands=np.diff(chain("wrist", "finger3-1"), axis=1)[:, 0],
    )
    return retarget(p, r, rest, lock_flat=True), rest, b, w


def cross_stop(core, targets, p, r, *, distance, height, volume=None, stoop=0):
    """Adapt forward (-Y) walking to a transverse rail and brake in double support."""
    from scipy.spatial.transform import Rotation
    from scipy.interpolate import PchipInterpolator

    if not np.isfinite([distance, height]).all() or min(distance, height) <= 0:
        raise ValueError("Positive finite distance and height required")
    a, rest, b, w = walking(core, targets, p, r)
    feet = a["feet"]
    root = a["root"]
    f = np.arange(len(root))
    contacts = sorted(
        (i, e, j, -feet[i:e, j, 1].mean())
        for j in range(2)
        for i, e in windows(a["active"][:, j])
    )
    candidates = [
        (abs((x[3] + y[3]) / 2 - distance), k)
        for k, (x, y) in enumerate(zip(contacts, contacts[1:]))
        if 2 <= k < len(contacts) - 3 and x[2] != y[2]
    ]
    if not candidates:
        raise ValueError("Need a forward approach and recovery steps")
    _, k = min(candidates)
    before, lead, trail, last = contacts[k : k + 4]
    if (
        not before[3] < lead[3] < trail[3] < last[3]
        or before[3] <= 0
        or last[0] >= trail[1]
    ):
        raise ValueError("Need forward walking with double support")
    scale = distance / ((before[3] + lead[3]) / 2)
    if not 0.8 < scale < 1.25:
        raise ValueError("Rail outside the usable stride")
    feet[:, :, 1] *= scale
    root[:, 1] *= scale

    def ease(x):
        u = np.clip(x, 0, 1)
        return u * u * (3 - 2 * u)

    for index in [k + 1, k + 2]:
        i, e, j, _ = contacts[index]
        start = contacts[index - 2][1] - 1
        if i <= start or contacts[index - 2][2] != j:
            raise ValueError("Alternating steps required")
        q = feet[start : i + 1, j]
        # Lift early enough for the toe and keep the heel clear past the rail.
        t = np.linspace(0, 1, len(q))
        u = (distance + q[0, 1]) / (q[0, 1] - q[-1, 1])
        peak = np.clip(u, 0.32, 0.68)
        q[:, 1] = np.interp(
            PchipInterpolator(
                [0, peak - 0.18, peak + 0.18, 1],
                [0, max(0.02, u - 0.23), min(0.98, u + 0.18), 1],
            )(t),
            t,
            q[:, 1],
        )
        q[:, 2] += (
            (height + 0.038)
            * ease(t / (peak - 0.17))
            * ease((1 - t) / (1 - peak - 0.17))
        )
    end = last[0]
    start = lead[1] - 1
    j = last[2]
    feet[:, j, 1] += ease((f - start) / (end - start)) * (
        last[3] * scale - trail[3] * scale - 0.25
    )
    freeze = min(end + 1, trail[1] - 1)
    stop = feet[freeze].mean(0)
    for j in range(2):
        blend = ease((f - (end - 4)) / 5)
        feet[:, j, 2] += blend * (rest["legs"][j, 2, 2] - feet[freeze, j, 2])
        for key in ["foot", "toe"]:
            name = key + "LR"[j]
            a[name] = Rotation.from_rotvec(
                Rotation.from_matrix(a[name]).as_rotvec() * (1 - blend[:, None])
            ).as_matrix()
        # Re-evaluate plantar support after braking changes heel and toe pitch.
        ankle, ball = rest["legs"][j, 2:]
        offsets = sole_offsets(
            rest["skin"], ankle, ball, a["foot" + "LR"[j]], a["toe" + "LR"[j]], j
        )
        floor = -offsets[:, :, 2].min(axis=1)
        feet[:, j, 2] = np.maximum(feet[:, j, 2], floor)
        feet[end : freeze + 1, j, 2] = floor[end : freeze + 1]
    for side in "LR":
        a["yaw" + side][freeze:] = a["yaw" + side][freeze]
    for x in [feet, a["rotation"], a["chest"], a["head"]]:
        x[freeze:] = x[freeze]
    root[freeze:] = root[freeze]
    brake = ease((f - start) / (freeze - start))
    root[:, :2] += brake[:, None] * (stop[:2] - root[freeze, :2])
    root[:, 2] -= 0.055 * np.exp(-(((f - end) / 4) ** 2))
    C = a["rotation"]
    hip = a["hip"]
    move = root - act(C, hip - b["root"][1]) - b["root"][1]
    rot = {
        "root": C,
        "spine02": a["chest"] @ Rotation.from_euler("x", np.deg2rad(stoop)).as_matrix(),
        "head": a["head"],
    }
    for j, s in enumerate("LR"):
        leg = rest["legs"][j, :3]
        axis = leg[2] - leg[0]
        bend = leg[1] - leg[0]
        bend -= axis * (bend @ axis) / (axis @ axis)
        _, _, th, sh = hinge(
            leg,
            root + act(C, leg[0] - hip),
            feet[:, j],
            -a["yaw" + s][:, :, 1],
            rest_pole=bend,
        )
        suf = "." + s
        rot["upperleg01" + suf] = th
        rot["lowerleg01" + suf] = sh
        for key in ("foot", "toe"):
            a[key + s][freeze:] = a[key + s][freeze]
        rot["foot" + suf] = a["foot" + s]
        for bone in b:
            if bone.startswith("toe") and bone.endswith("-1" + suf):
                rot[bone] = a["toe" + s]
        for key, bone in [
            ("upper", "upperarm01"),
            ("lower", "lowerarm01"),
            ("hand", "wrist"),
        ]:
            x = a[key + s]
            x[freeze:] = x[freeze]
            rot[bone + suf] = x
    skin = rest["skin"]
    region, soft = regional(skin, b, w, **(volume or {}))
    hand = prepare(core, targets, skin, 1, np.zeros(3))
    for s, sign in [("L", -1), ("R", 1)]:
        curl(hand, s, flex=sign * 0.76)
    return dict(
        **local_keys(b, rot),
        move=move,
        region=region,
        soft=soft,
        lag=np.zeros(len(f)),
        grip=hand["rest"] - skin,
        close=np.full(len(f), 0.32),
        crossing=np.array([lead[0], trail[0], freeze]),
    )
