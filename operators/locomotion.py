"""Blend registered BVH takes in motion space before stance and FK fitting."""

import numpy as np
from scipy.spatial.transform import Rotation
from .mocap import read_bvh


def join(first, second, overlap, search):
    """Align heading and match overlap by pose, velocity and foot phase. Same skeleton."""
    p, r, parents, offset = first
    q, s, tree, bind = second
    if parents != tree or any(
        not np.allclose(bind[k], offset[k], atol=0.001) for k in tree
    ):
        raise ValueError("Register both clips to a common skeleton first")
    n, m = len(p["Hips"]), len(q["Hips"])
    if overlap < 3 or search < 0 or min(n, m) < overlap + search:
        raise ValueError("Short transition")
    markers = [
        side + k
        for side in ["Left", "Right"]
        for k in ["Foot", "ToeBase", "Leg", "ForeArm", "Hand"]
    ]

    def features(x):
        y = np.stack([x[k] for k in markers], 1)
        return y - x["Hips"][:, None], np.gradient(y, axis=0)

    a, da = features(p)
    b, db = features(q)

    def heading(x):
        step = np.diff(x[:, :2], axis=0).mean(0)
        return np.arctan2(step[0], -step[1])

    best = np.inf
    for tail in range(search + 1):
        i = n - overlap - tail
        for j in range(search + 1):
            left = slice(i, i + overlap)
            right = slice(j, j + overlap)
            angle = heading(p["Hips"][left]) - heading(q["Hips"][right])
            R = Rotation.from_rotvec([0, 0, angle]).as_matrix()
            pos = a[left] - b[right] @ R.T
            vel = da[left] - db[right] @ R.T
            cost = np.mean(pos**2) + 2 * np.mean(vel**2)
            if cost < best:
                best = cost
                choice = i, j, R
    i, j, R = choice
    t = np.linspace(0, 1, overlap)[:, None]
    t = t * t * (3 - 2 * t)
    out = {}
    for k in r:
        x = r[k][i : i + overlap]
        y = R @ s[k][j:]
        delta = Rotation.from_matrix(y[:overlap] @ x.transpose(0, 2, 1)).as_rotvec()
        mix = Rotation.from_rotvec(t * delta).as_matrix() @ x
        out[k] = np.concatenate([r[k][:i], mix, y[overlap:]])
    # Blend travel increments, not global positions at different speeds.
    x = p["Hips"][i : i + overlap]
    y = q["Hips"][j:] @ R.T
    w = (t[1:] + t[:-1]) / 2
    xy = x[0, :2] + np.cumsum(
        (1 - w) * np.diff(x[:, :2], axis=0) + w * np.diff(y[:overlap, :2], axis=0),
        axis=0,
    )
    mix = x * (1 - t) + y[:overlap] * t
    mix[1:, :2] = xy
    y[:, :2] += xy[-1] - y[overlap - 1, :2]
    points = {"Hips": np.concatenate([p["Hips"][:i], mix, y[overlap:]])}
    for k, parent in parents.items():
        if parent:
            points[k] = points[parent] + out[parent] @ offset[k]
    return (points, out, parents, offset), dict(
        start=i, end=i + overlap - 1, incoming=j, cost=float(best)
    )


def sequence(paths, fps=24, *, overlap=9, search=12):
    takes = iter(paths)

    def take(path):
        p, r, tree, offset = read_bvh(path, fps, structure=True)
        # Reject discontinuous capture initialization before matching.
        jump = np.max(
            [
                np.linalg.norm(np.diff(p[k] - p["Hips"], axis=0), axis=1)
                for k in ("LeftHand", "RightHand")
            ],
            axis=0,
        )
        limit = 0.5 * np.linalg.norm(p["LeftUpLeg"][0] - p["LeftFoot"][0])
        i = 0
        while i < min(3, len(jump)) and jump[i] > limit:
            i += 1
        return (
            {k: x[i:] for k, x in p.items()},
            {k: x[i:] for k, x in r.items()},
            tree,
            offset,
        )

    current = take(next(takes))
    cuts = []
    for path in takes:
        current, cut = join(current, take(path), overlap, search)
        cuts.append(cut)
    return *current[:2], cuts


def hand_fields(core, targets, neutral):
    """Transport MakeHuman phalanx flexion to the corresponding Rigify hand."""
    from .hand_capture import prepare, curl, read_core

    raw = read_core(core, targets)[0]
    hands = prepare(core, targets, raw, 1, np.zeros(3))
    result = {}
    for s, sign in [("L", -1), ("R", 1)]:
        fingers = hands[s + "finger"]
        ids = fingers.sum((0, 1)) > 0.65
        a, b = raw[ids], neutral[ids]
        A = a - a.mean(0)
        B = b - b.mean(0)
        R = Rotation.align_vectors(B, A)[0].as_matrix()
        scale = np.linalg.norm(B) / np.linalg.norm(A)
        for label, amount in [("rest", 0.31), ("run", 0.64)]:
            hands["rest"] = raw.copy()
            curl(hands, s, flex=sign * amount)
            delta = (hands["rest"] - raw) @ R.T * scale
            result[s + label] = delta
    return result
