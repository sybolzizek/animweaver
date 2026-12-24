"""Reconstruct a travelling counter-arm from a sparse screen trace and occlusion.

Depth is relative to the actor's shoulder, expressed in arm lengths. The image
observations refer to the knuckle line. No per-frame transforms are required.
"""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation as Rot
from .intent import ease
from .body_tasks import act, origins
from .foreshorten import _world, _turn
from .impact_lens import _axes
from .partner_motion import unit, mix
from .stance import basis, hinge


def _put(tracks, key, ix, goal, weight):
    n = len(tracks["time"])
    q = tracks.setdefault(key, np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)))
    src = Rot.from_quat(q[ix][:, [1, 2, 3, 0]]).as_matrix()
    rot = _turn(src, goal, weight)
    out = Rot.from_matrix(rot).as_quat()[:, [3, 0, 1, 2]]
    q[ix] = out * np.where(np.sum(out * q[ix], axis=1, keepdims=True) < 0, -1, 1)
    q[1:] *= np.cumprod(np.where(np.sum(q[1:] * q[:-1], axis=1) < 0, -1, 1))[:, None]


def _skeleton(rest):
    return {
        k: (par, np.array(x) * rest["scale"], np.array(y) * rest["scale"])
        for k, (par, x, y) in rest["bones"].items()
    }


def _hand(b, s):
    direction = b["finger3-1" + s][1] - b["wrist" + s][1]
    edge = b["finger2-1" + s][1] - b["finger5-1" + s][1]
    return basis(direction, edge), np.linalg.norm(direction)


def _marks(tracks, b, actor, s, ix):
    R = _world(tracks, actor, b, ix)
    # Translation calibration is implicit in the existing keyed shoulder.
    p = origins(b, R, np.zeros((len(ix), 3)))
    offset = tracks[actor + ":shoulder" + s][ix] - p["upperarm01" + s]
    for tag, k in [("elbow", "lowerarm01"), ("wrist", "wrist"), ("hand", "finger3-1")]:
        tracks[actor + ":" + tag + s][ix] = p[k + s] + offset


def fan(tracks, rest, *, side, curve, actor="A"):
    """Blend open hook to closed fist using absolute curl angles.
    Curve rows contain frame, influence, closure, spread. Thumb opposition
    moves outside the bent phalanges. Finger bases follow their metacarpals.
    """
    t = tracks["time"]
    seq = np.asarray(curve, float)
    ix = np.flatnonzero((t >= seq[0, 0]) & (t <= seq[-1, 0]))
    w, c, scale = PchipInterpolator(seq[:, 0], seq[:, 1:])(t[ix]).T
    if np.any(np.abs(c - 0.5) > 0.501) or np.any(np.abs(w - 0.5) > 0.501):
        raise ValueError("Influence and closure must be in [0,1]")
    b = _skeleton(rest)
    s = "." + side
    j = 1 if side == "L" else -1
    axes, _ = _hand(b, s)
    # Flexion is measured relative to a straight finger. The bind hand may
    # already be half curled; simply adding curl doubles that angle.
    for digit, (spread, base, pip, dip) in enumerate(
        ((18, 3, 39, 27), (3, 20, 47, 27), (-6, 34, 54, 31), (-14, 42, 57, 32)), 2
    ):
        theta = np.zeros_like(c)
        prev = np.broadcast_to(np.eye(3), (len(ix), 3, 3))
        outward = np.deg2rad((spread * scale * (1 - c) + (3.4 - digit) * 1.5 * c))
        for k, (angle, closed) in enumerate(zip((base, pip, dip), (73, 89, 47)), 1):
            key = f"finger{digit}-{k}" + s
            theta += np.deg2rad((1 - c) * angle + c * (closed + (digit - 3) * 1.15))
            zero = basis(b[key][2] - b[key][1], axes[:, 1])
            rot = (
                axes
                @ Rot.from_euler(
                    "ZY", np.stack([outward, -j * theta], axis=1)
                ).as_matrix()
                @ zero.T
            )
            _put(tracks, actor + "_" + key, ix, prev.transpose(0, 2, 1) @ rot, w)
            prev = rot
    # Active thumb: folded over the proximal index and middle, never trapped
    # under the fingertips. In the extension leave open space for the index.
    prev = np.broadcast_to(np.eye(3), (len(ix), 3, 3))
    for k, (opened, shut) in enumerate(
        zip(
            ((0.43, 0.82, 0.32), (0.73, 0.57, 0.47), (0.83, 0.3, 0.41)),
            ((0.63, 0.56, 0.54), (0.57, -0.12, 0.81), (0.45, -0.88, -0.07)),
        ),
        1,
    ):
        key = f"finger1-{k}" + s
        v = unit(b[key][2] - b[key][1])
        aim = act(axes, unit(mix(np.array(opened), np.array(shut), c)) * [1, 1, j])
        u = act(prev, v)
        axis = np.cross(u, aim)
        theta = np.arctan2(np.linalg.norm(axis, axis=1), (u * aim).sum(1))
        change = Rot.from_rotvec(unit(axis) * theta[:, None]).as_matrix()
        _put(tracks, actor + "_" + key, ix, prev.transpose(0, 2, 1) @ change @ prev, w)
        prev = change @ prev
    _marks(tracks, b, actor, s, ix)


def trace(
    tracks,
    rest,
    rows,
    observations,
    *,
    actor="A",
    side="R",
    aspect=16 / 9,
    sensor=24,
    sweep=None,
    cover=None,
):
    """Timed rows are (frame, x, y, depth behind shoulder, blend).
    Project the MCP ray into the arm's reach volume. Let the elbow stay
    outboard of the torso while the forearm folds into a shoulder guard.
    """
    t = tracks["time"]
    obs = np.asarray(observations, float)
    if (
        len(rows) != len(t)
        or obs.ndim != 2
        or obs.shape[1] != 5
        or not np.isfinite(obs).all()
    ):
        raise ValueError("Need complete camera rows and ordered screen observations")
    ix = np.flatnonzero((t >= obs[0, 0]) & (t <= obs[-1, 0]))
    x, y, offset, w = PchipInterpolator(obs[:, 0], obs[:, 1:])(t[ix]).T
    b = _skeleton(rest)
    suffix = "." + side
    j = 1 if side == "L" else -1
    src = _world(tracks, actor, b, ix)
    cam = np.asarray(rows)[ix]
    eye = cam[:, 1:4]
    n = unit(eye - cam[:, 4:7])
    right, up, n = _axes(
        np.degrees(np.arctan2(n[:, 0], -n[:, 1])),
        np.degrees(np.arcsin(n[:, 2])),
        np.degrees(cam[:, 8]),
    ).transpose(1, 0, 2)
    s = tracks[actor + ":shoulder" + suffix][ix]
    h = np.array([b[k + suffix][1] for k in ("upperarm01", "lowerarm01", "wrist")])
    hand, radius = _hand(b, suffix)
    span = np.linalg.norm(np.diff(h, axis=0), axis=1).sum()
    delta = unit(h[2] - h[1])
    h[2] += delta * radius
    z = ((eye - s) * n).sum(1) + offset * span
    ray = (
        -n
        + (right * ((x - 0.5) * aspect)[:, None] + up * (0.5 - y)[:, None])
        * sensor
        / cam[:, 7, None]
    )
    target = eye + z[:, None] * ray
    # Seek the rear half-space reported by the trace, outside the near ear.
    skull = tracks[actor + ":eyes"][ix] + act(src["head"], [0, 0.14 * span, 0])
    sep = target - skull
    target += (
        unit(sep) * np.maximum(0, 0.316 * span - np.linalg.norm(sep, axis=1))[:, None]
    )
    outside = unit(s - tracks[actor + ":core"][ix])
    pole = unit(0.58 * j * right - 0.56 * up + 1.1 * outside - 0.68 * n)
    if cover is not None:
        # A screen observation in a hidden interval is a bound, not the
        # centre of a visible fist. Move it to the far temple's silhouette,
        # leave the hand behind that surface, and tuck the cuff inboard.
        enter, settle, expose, clear = cover
        if not enter < settle <= expose < clear:
            raise ValueError("Invalid occlusion interval")
        alpha = ease((t[ix] - enter) / (settle - enter)) * ease(
            (clear - t[ix]) / (clear - expose)
        )
        head_depth = np.sum((eye - skull) * n, axis=1)
        # Stay tangent to the crown including the knuckle radius. The cuff
        # can disappear behind the hair but the top of the fist peeks out.
        temple = skull + span * (j * 0.313 * right + 0.125 * up)
        depth = np.maximum(head_depth + 0.34 * span, z)
        tucked = eye + (temple - eye) * (depth / head_depth)[:, None]
        target = mix(target, tucked, alpha)
        pole = unit(
            mix(
                pole,
                unit(-1.4 * j * right - 0.41 * up + 0.75 * outside - 0.73 * n),
                alpha,
            )
        )
    if sweep is not None:
        a, d = sweep
        if d <= a:
            raise ValueError("The elbow must lead into the sweep")
        progress = ease((t[ix] - a) / (d - a))
        pole = unit(mix(pole, unit(0.78 * up - 0.91 * n + 0.35 * outside), progress))
    mid, end, U, F = hinge(h, s, target, pole, rest_pole=[0, 1, 0], flex=(0.18, 2.46))
    v = unit(end - mid)
    radial = 0.18 * j * right + 0.7 * up + 0.63 * n
    wrist = basis(v, radial) @ hand.T
    q = Rot.from_matrix(wrist @ F.transpose(0, 2, 1)).as_quat()
    angle = 2 * np.arctan2((q[:, :3] * v).sum(1), q[:, 3])
    angle = np.unwrap((angle + np.pi) % (np.pi * 2) - np.pi)
    angle -= np.round(np.median(angle) / (np.pi * 2)) * np.pi * 2

    def roll(p):
        return Rot.from_rotvec(v * (angle * p)[:, None]).as_matrix() @ F

    parent = src["clavicle" + suffix]
    for key, goal in (
        ("upperarm01", U),
        ("lowerarm01", roll(0.24)),
        ("lowerarm02", roll(0.84)),
        ("wrist", wrist),
    ):
        _put(
            tracks, actor + "_" + key + suffix, ix, parent.transpose(0, 2, 1) @ goal, w
        )
        parent = goal
    _marks(tracks, b, actor, suffix, ix)
    return np.linalg.norm(tracks[actor + ":hand" + suffix][ix] - target, axis=1)
