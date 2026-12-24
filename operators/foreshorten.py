"""Foreshortened hand acting for a captured close-up on an existing pair.

The end goal is a camera ray, with depth solved on the actor's own arm
sphere. Trunk and neck counter-rotate before both elbows are projected.
"""

import numpy as np
from scipy.spatial.transform import Rotation as Rot
from .body_tasks import act, origins, local_keys
from .intent import ease
from .impact_lens import _axes
from .partner_motion import mix, unit, rotate
from .stance import hinge, basis


def _world(data, actor, bones, idx):
    R = {}

    def fetch(k):
        if k is None:
            return np.eye(3)
        if k in R:
            return R[k]
        p = fetch(bones[k][0])
        q = data.get(actor + "_" + k)
        if q is None:
            return p
        R[k] = p @ Rot.from_quat(q[idx][:, [1, 2, 3, 0]]).as_matrix()
        return R[k]

    for k in bones:
        fetch(k)
    return R


def _turn(src, dst, w):
    diff = Rot.from_matrix(dst @ src.swapaxes(-2, -1)).as_rotvec()
    diff = Rot.from_rotvec(w[:, None] * diff)
    return diff.as_matrix() @ src


def _at_depth(start, cam, ray, reach):
    """Closest point on forward limb arc under a perspective projection."""
    d = cam - start
    ahead = np.sum(ray * d, axis=-1, keepdims=True)
    delta = d - ahead * ray
    height = np.sqrt(np.maximum(0, reach**2 - np.sum(delta**2, axis=-1, keepdims=True)))
    return start + unit(delta + ray * height) * reach


def apply(
    tracks,
    rest,
    *,
    actor="A",
    side="L",
    first=735,
    last=813,
    view=(85.0, -18.0, 27.0, 0.85, 30.0, 0.59, 0.23),
    gate=(0.73, 0.76),
    times=(0.40, 0.54, 0.875, 1.0),
    turn=27.0,
    aspect=16 / 9,
    sensor=24.0,
):
    """Stage an invitation gesture. Gate gives the projected wrist location.
    View is (azimuth, elevation, roll, frame height, lens, eye_u, eye_v).
    Times are fractional entry, peak, release and exit of the action window.
    """
    t = np.asarray(tracks["time"])
    if (
        last <= first
        or sensor <= 0
        or side not in ("L", "R")
        or min(np.diff(times)) <= 0
    ):
        raise ValueError("Invalid gesture or camera interval")
    a, b, c, d = times
    u = (t - first) / (last - first)
    idx = np.flatnonzero((u > a) & (u < d))
    if not len(idx):
        return tracks
    u = u[idx]
    w = ease((u - a) / (b - a)) * ease((d - u) / (d - c))
    j = 1 if side == "L" else -1
    az, el, roll, h, lens, x, y = view
    right, up, n = _axes(az, el, roll)
    dist = h * lens / sensor
    scale = rest["scale"]
    skeleton = {
        k: (par, np.array(v) * scale, np.array(z) * scale)
        for k, (par, v, z) in rest["bones"].items()
    }
    R = _world(tracks, actor, skeleton, idx)
    old = R.copy()
    marker = actor + ":"
    prefix = actor + "_"
    move = tracks[prefix + "move"][idx] * scale
    # Distribute the turn across the rib cage, recover eye direction through the neck.
    zeros = w * 0
    for i, k in enumerate(("spine05", "spine04", "spine03", "spine02", "spine01"), 1):
        R[k] = rotate(zeros, zeros, -j * turn * w * i / 5) @ old[k]
    for k, r in zip(("neck01", "neck02", "neck03", "head"), (0.25, 0.54, 0.78, 1.0)):
        R[k] = (
            rotate(zeros, zeros, -j * turn * w * (1 - 0.74 * r))
            @ old[k]
            @ rotate(23 * r * w, zeros, zeros)
        )
    for s in (".L", ".R"):
        k = "clavicle" + s
        R[k] = R["spine01"] @ old["spine01"].transpose(0, 2, 1) @ old[k]
    p = origins(skeleton, R, move)
    eyes = 0.5 * (p["eye.L"] + p["eye.R"])
    cam = eyes + right * ((0.5 - x) * aspect * h) + up * ((y - 0.5) * h) + n * dist
    ray = unit(
        n * dist - right * ((gate[0] - 0.5) * h * aspect) + up * ((gate[1] - 0.5) * h)
    )
    for suffix, facing in [(".L", 1), (".R", -1)]:
        lead = side == suffix[1]
        arm = np.array(
            [skeleton[k + suffix][1] for k in ("upperarm01", "lowerarm01", "wrist")]
        )
        A = np.linalg.norm(np.diff(arm, axis=0), axis=-1).sum()
        S = p["upperarm01" + suffix]
        original = tracks[marker + "wrist" + suffix][idx]
        axis = unit(original - tracks[marker + "shoulder" + suffix][idx])
        oldpole = (
            tracks[marker + "elbow" + suffix][idx]
            - tracks[marker + "shoulder" + suffix][idx]
        )
        oldpole = unit(oldpole - axis * np.sum(axis * oldpole, axis=-1, keepdims=True))
        if lead:
            target = _at_depth(S, cam, ray, A * 0.902)
            pole = unit(right * j * 0.7 - up * 0.76 + n * 0.12)
        else:
            target = tracks[marker + "hip"][idx] + A * (
                -0.48 * j * right + 0.16 * up - 0.28 * n
            )
            pole = unit(-j * right - 0.23 * up - 0.24 * n)
        elbow, hand, U, F = hinge(
            arm,
            S,
            mix(original, target, w),
            unit(mix(oldpole, pole, w)),
            rest_pole=[0, 1, 0],
            flex=(0.11, 2.57),
        )
        R["upperarm01" + suffix] = U
        R["lowerarm01" + suffix] = F
        forearm = unit(hand - elbow)
        reach = skeleton["finger3-1" + suffix][1] - arm[2]
        edge = skeleton["finger2-1" + suffix][1] - skeleton["finger5-1" + suffix][1]
        local = basis(reach, edge)
        if lead:
            toward = unit(cam - hand)
            pointing = unit(0.65 * toward + 0.56 * up + 0.43 * j * right)
            radial = up - 0.18 * j * right
            dest = basis(pointing, radial) @ local.T
        else:
            dest = (
                F
                @ old["lowerarm01" + suffix].transpose(0, 2, 1)
                @ old["wrist" + suffix]
            )
        wrist = _turn(old["wrist" + suffix], dest, w)
        rel = Rot.from_matrix(wrist @ F.transpose(0, 2, 1)).as_rotvec()
        spin = np.sum(rel * forearm, axis=-1, keepdims=True) * forearm
        R["lowerarm02" + suffix] = Rot.from_rotvec(spin * 0.49).as_matrix() @ F
        R["wrist" + suffix] = wrist
        for k, v in [
            ("shoulder", S),
            ("elbow", elbow),
            ("wrist", hand),
            ("hand", hand + act(wrist, reach)),
        ]:
            tracks[marker + k + suffix][idx] = v
        # Stagger distal closure. Give the index a straighter base.
        for digit in range(2, 6):
            orient = wrist
            src = old["wrist" + suffix]
            for phalanx in range(1, 4):
                key = f"finger{digit}-{phalanx}" + suffix
                q = src.transpose(0, 2, 1) @ old[key]
                if lead:
                    bend = np.deg2rad(
                        ((-6, 35, 31), (20, 60, 25), (26, 66, 28), (34, 70, 31))[
                            digit - 2
                        ][phalanx - 1]
                    )
                    spread = (
                        np.deg2rad((27, 2, -5, -12)[digit - 2]) if phalanx == 1 else 0
                    )
                    rot = Rot.from_rotvec(
                        -j * bend * local[:, 1] + spread * local[:, 2]
                    ).as_matrix()
                    q = _turn(q, rot, w)
                orient = orient @ q
                R[key] = orient
                src = old[key]
    tracks[marker + "matrix"][idx] = R["head"]
    prior = origins(skeleton, old, move)
    for mark, bone in [
        ("eyes", "head"),
        ("temple", "head"),
        ("chin", "head"),
        ("brow", "head"),
        ("neck", "neck02"),
        ("chest", "spine01"),
        ("core", "spine01"),
        ("ribs", "spine02"),
    ]:
        m = tracks[marker + mark]
        parent = "head" if mark == "neck" else "spine01" if mark == "ribs" else bone
        m[idx] = p[bone] + act(
            R[parent] @ old[parent].transpose(0, 2, 1), m[idx] - prior[bone]
        )
    for k, q in local_keys(skeleton, R).items():
        if k in ("root",) or k.startswith(("upperleg", "lowerleg", "foot")):
            continue
        dst = tracks[prefix + k]
        q *= np.where((q * dst[idx]).sum(1, keepdims=True) < 0, -1, 1)
        dst[idx] = q
    return tracks


def counterpose(
    tracks,
    rest,
    *,
    first=735,
    last=813,
    actor="A",
    side="L",
    view=(85.0, -18.0, 27.0, 0.85, 30.0, 0.59, 0.23),
    support_gate=(0.355, 0.27),
    reach_gate=(0.71, 0.73),
    preserve_support=False,
    times=(0.34, 0.54, 0.885, 1.0),
    aspect=16 / 9,
    sensor=24.0,
):
    """Open the silhouette of a counter-gesture in a pinned close-up.

    All four entry/hold/release markers are fractions of the requested range.
    Wrist goals are rays in the eye-framed camera at the crest of the gesture.
    Arm angles blend in local space, retaining lengths at every subdivision.
    """
    if (
        side not in ("L", "R")
        or last <= first
        or not 0 <= times[0] < times[1] < times[2] < times[3] <= 1
    ):
        raise ValueError("Invalid counter-gesture window")
    t = (tracks["time"] - first) / (last - first)
    a, b, c, d = times
    idx = np.flatnonzero((t > a) & (t < d))
    if not len(idx):
        return tracks
    u = t[idx]
    w = ease((u - a) / (b - a)) * ease((d - u) / (d - c))
    prefix = actor + "_"
    marks = actor + ":"
    scale = rest["scale"]
    bones = {
        k: (par, np.array(v) * scale, np.array(z) * scale)
        for k, (par, v, z) in rest["bones"].items()
    }
    az, el, roll, h, mm, x, y = view
    right, up, n = _axes(az, el, roll)
    cam = tracks[marks + "eyes"][idx] + h * (
        right * (0.5 - x) * aspect + up * (y - 0.5) + n * mm / sensor
    )
    src = _world(tracks, actor, bones, idx)
    rot = src.copy()
    for s, j in ((".L", 1), (".R", -1)):
        lead = side == s[1]
        if preserve_support and not lead:
            continue
        f = 1 if side == "L" else -1
        root = tracks[marks + "shoulder" + s][idx]
        rest_chain = np.array(
            [bones[b + s][1] for b in ("upperarm01", "lowerarm01", "wrist")]
        )
        lengths = np.linalg.norm(np.diff(rest_chain, axis=0), axis=-1)
        gx, gy = reach_gate if lead else support_gate
        ray = unit(n * mm / sensor - right * ((gx - 0.5) * aspect) + up * (gy - 0.5))
        end = _at_depth(root, cam, ray, lengths.sum() * (0.906 if lead else 0.845))
        if lead:
            pole = 0.70 * f * right - 0.76 * up + 0.12 * n
        else:
            pole = -0.96 * f * right - 0.36 * up + 0.27 * n
        mid, end, U, F = hinge(
            rest_chain, root, end, pole, rest_pole=[0, 1, 0], flex=(0.14, 2.48)
        )
        fore = unit(end - mid)
        reach = bones["finger3-1" + s][1] - rest_chain[-1]
        radial = bones["finger2-1" + s][1] - bones["finger5-1" + s][1]
        local = basis(reach, radial)
        if lead:
            desired = unit(0.72 * unit(cam - end) + 0.52 * up + 0.48 * f * right)
            edge = up - 0.07 * f * right
        else:
            desired = unit(0.75 * fore + 0.22 * f * right + 0.26 * up)
            edge = right * f + 0.14 * n
        palm = basis(desired, edge) @ local.T
        angular = Rot.from_matrix(palm @ F.transpose(0, 2, 1)).as_rotvec()
        roll = fore * np.sum(angular * fore, axis=1, keepdims=True)
        rot["upperarm01" + s] = U
        rot["lowerarm01" + s] = F
        rot["lowerarm02" + s] = Rot.from_rotvec(roll * 0.54).as_matrix() @ F
        rot["wrist" + s] = palm
        # A grip elsewhere in the take can create explicit palm channels.
        # Transport them through the new wrist before converting to local keys.
        swing = palm @ src["wrist" + s].transpose(0, 2, 1)
        for key in src:
            if key.endswith(s) and key.startswith(("metacarpal", "finger1-")):
                rot[key] = swing @ src[key]
        for digit in range(2, 6):
            parent = rot.get(f"metacarpal{digit-1}" + s, palm)
            for joint in range(1, 4):
                if lead:
                    bend = ((-9, 48, 45), (10, 48, 32), (19, 62, 35), (26, 67, 34))[
                        digit - 2
                    ][joint - 1]
                    spread = (24, 6, -5, -13)[digit - 2] if joint == 1 else 0.0
                else:
                    bend = (48, 69, 34)[joint - 1] + 3 * (digit - 2)
                    spread = (6, 2, -2, -5)[digit - 2] if joint == 1 else 0.0
                q = Rot.from_rotvec(
                    np.deg2rad(-j * bend * local[:, 1] + spread * local[:, 2])
                ).as_matrix()
                parent = parent @ q
                rot[f"finger{digit}-{joint}" + s] = parent
    for k, q in local_keys(bones, rot).items():
        if not k.startswith(("upperarm", "lowerarm", "wrist", "finger")):
            continue
        if preserve_support and not k.endswith("." + side):
            continue
        dst = tracks[prefix + k]
        prior = Rot.from_quat(dst[idx][:, [1, 2, 3, 0]]).as_matrix()
        target = Rot.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
        pose = _turn(prior, target, w)
        if k.startswith("wrist"):
            vec = Rot.from_matrix(pose).as_rotvec()
            angle = np.linalg.norm(vec, axis=-1, keepdims=True)
            pose = Rot.from_rotvec(
                vec * np.minimum(1, np.deg2rad(60) / np.maximum(1e-7, angle))
            ).as_matrix()
        vals = Rot.from_matrix(pose).as_quat()[:, [3, 0, 1, 2]]
        vals *= np.where((vals * dst[idx]).sum(1, keepdims=True) < 0, -1, 1)
        dst[idx] = vals
    final = _world(tracks, actor, bones, idx)
    points = origins(bones, final, tracks[prefix + "move"][idx] * scale)
    for s in (".L", ".R"):
        if preserve_support and not s.endswith(side):
            continue
        for key, tag in (
            ("lowerarm01", "elbow"),
            ("wrist", "wrist"),
            ("finger3-1", "hand"),
        ):
            tracks[marks + tag + s][idx] = points[key + s]
    return tracks
