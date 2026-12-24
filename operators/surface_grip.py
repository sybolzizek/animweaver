"""Side-on, overhand grip for a pair of solved humanoids. World units are metres."""

import numpy as np
from scipy.spatial.transform import Rotation

from .body_tasks import act, local_keys
from .partner_motion import unit, arms
from .stance import basis, hinge


def _world(tracks, actor, rest, name, ix):
    chain = []
    while name:
        key = actor + "_" + name
        if key in tracks:
            chain.append(
                Rotation.from_quat(tracks[key][ix][:, [1, 2, 3, 0]]).as_matrix()
            )
        name = rest[name][0]
    R = np.eye(3)
    for r in reversed(chain):
        R = R @ r
    return R


def _bend(R, link, toward):
    """Place a phalanx along a surface tangent with minimum axial roll."""
    d = unit(act(R, link))
    n = unit(toward)
    v = np.cross(d, n)
    angle = np.arctan2(np.linalg.norm(v, axis=1), np.einsum("ij,ij->i", d, n))
    return Rotation.from_rotvec(unit(v) * angle[:, None]).as_matrix() @ R


def apply(
    tracks,
    rest,
    *,
    actor="A",
    target="B",
    side="L",
    first=1131,
    last=1233,
    thumb_opposition=0.39,
):
    """Update only the selected arm and its world-space witnesses, in place.

    The interval must be cut-bounded. A neck frame is inferred from the two
    hips and the opponent's head. Direct fingers down around its near surface
    instead of driving a wrist into a neck joint. Retain the clavicle pose.
    """
    if (
        side not in ("L", "R")
        or first > last
        or actor == target
        or not 0 <= thumb_opposition <= 1
    ):
        raise ValueError("Invalid overhand grip")
    times = tracks["time"]
    ix = np.flatnonzero((times >= first) & (times <= last))
    if not len(ix):
        raise ValueError("No grip samples")
    s = "." + side
    sign = 1 if side == "L" else -1
    a = actor + ":"
    b = target + ":"
    bones = rest["bones"]
    S = tracks[a + "shoulder" + s][ix]
    arm = np.array([bones[k + s][1] for k in arms])
    scale = np.median(
        np.linalg.norm(tracks[a + "elbow" + s][ix] - S, axis=1)
    ) / np.linalg.norm(arm[1] - arm[0])
    arm *= scale

    def point(name):
        return np.array(bones[name + s][1]) * scale

    up = np.array([0.0, 0.0, 1.0])
    lateral = sign * unit(np.cross(up, tracks[b + "hip"][ix] - tracks[a + "hip"][ix]))
    approach = sign * np.cross(lateral, up)
    neck = tracks[b + "neck"][ix]
    chin = tracks[b + "chin"][ix]
    size = np.linalg.norm(tracks[b + "eyes"][ix] - chin, axis=1)[:, None]
    # Track the reveal of the throat as the jaw lifts. While the chin is
    # still tucked, enter from farther out and from underneath it.
    tucked = np.clip(1.0 - (chin - neck)[:, 2:3] / size, 0.0, 1.0)
    palm = point("finger3-1") - point("wrist")
    edge = point("finger2-1") - point("finger5-1")
    knuckle = neck + size * (
        (0.89 + 0.33 * tucked) * lateral - 0.14 * approach + (0.16 - 0.42 * tucked) * up
    )
    toward = unit(approach - 0.24 * lateral - 0.35 * up)
    hand = basis(toward, up - 0.51 * lateral) @ basis(palm, edge).T
    wrist = knuckle - act(hand, palm)
    elbow, wrist, U, F = hinge(
        arm,
        S,
        wrist,
        1.15 * lateral + 0.54 * up - 0.78 * approach,
        rest_pole=[0, 1, 0],
        flex=(0.11, 2.67),
    )
    axis = unit(wrist - elbow)
    spin = Rotation.from_matrix(hand @ F.transpose(0, 2, 1)).as_rotvec()
    roll = axis * np.sum(spin * axis, axis=1, keepdims=True)
    clavicle = "clavicle" + s
    R = {
        clavicle: _world(tracks, actor, bones, clavicle, ix),
        "upperarm01" + s: U,
        "lowerarm01" + s: F,
        "lowerarm02" + s: Rotation.from_rotvec(roll * 0.49).as_matrix() @ F,
        "wrist" + s: hand,
    }
    # Oppose the index without letting the proximal thumb bury itself
    # into the cheek when the chin rises. Roll the thumb base outward.
    thumb = "finger1-1" + s
    if thumb in bones:
        link = scale * np.subtract(bones[thumb][2], bones[thumb][1])
        initial = unit(act(hand, link))
        R[thumb] = _bend(
            hand, link, initial + 0.39 * lateral - thumb_opposition * approach
        )
        if actor + "_" + thumb not in tracks:
            tracks[actor + "_" + thumb] = np.tile([1.0, 0.0, 0.0, 0.0], (len(times), 1))
    # At the distal knuckles the fingers wrap progressively farther
    # around the cervical surface. The little finger starts farther out.
    for digit in range(2, 6):
        spread = (digit - 2) / 3
        p = wrist + act(hand, point(f"finger{digit}-1") - point("wrist"))
        current = hand
        for i in range(3):
            k = f"finger{digit}-{i + 1}" + s
            link = scale * np.subtract(bones[k][2], bones[k][1])
            arc = (0.92 - 0.43 * spread) - i * (0.44 - 0.1 * spread)
            tangent = np.sin(arc) * approach - np.cos(arc) * up
            goal = p + np.linalg.norm(link) * tangent
            along = ((goal - neck) * approach).sum(1, keepdims=True) / size
            surface = size * (0.72 - 0.63 * (along - 0.20) ** 2 + 0.09 * tucked)
            inward = ((goal - neck) * lateral).sum(1, keepdims=True) - surface
            curl = np.clip(inward / np.linalg.norm(link), -0.18, 0.65)
            current = _bend(current, link, tangent - lateral * curl)
            R[k] = current
            p += act(current, link)
        if digit == 3:
            tip = p.copy()
    for name, q in local_keys(bones, R).items():
        if name == clavicle:
            continue
        track = tracks[actor + "_" + name]
        if np.dot(track[ix[0]], q[0]) < 0:
            q = -q
        track[ix] = q
    palm_mid = wrist + act(hand, palm)
    for mark, pos in (
        ("elbow", elbow),
        ("wrist", wrist),
        ("hand", palm_mid),
        ("grip", palm_mid - 0.18 * size * lateral),
        ("tips", tip),
    ):
        key = a + mark + s
        if key not in tracks:
            tracks[key] = tracks[a + "hand" + s].copy()
        tracks[key][ix] = pos
    return tracks


def articulate(tracks, rest, *, actor="A", target="B", side="L", first=1131, last=1233):
    """Solve a hooked grip over the shoulder with independent palm rays.

    Input is an already staged paired performance. Preserve the upper-body
    action, re-seat the near arm, and drive all four metacarpals plus fifteen
    phalanges. Joint positions in the output refer to the actual FK chain.
    """
    t = tracks["time"]
    ix = np.flatnonzero((t >= first) & (t <= last))
    if not len(ix) or actor == target or side not in ("L", "R"):
        raise ValueError("Bad grip interval or actors")
    a, b, s = actor + ":", target + ":", "." + side
    sign = 1 if side == "L" else -1
    bones = rest["bones"]
    chain = np.array([bones[k + s][1] for k in arms])
    start = tracks[a + "shoulder" + s][ix]
    scale = np.median(
        np.linalg.norm(tracks[a + "elbow" + s][ix] - start, axis=1)
    ) / np.linalg.norm(chain[1] - chain[0])
    chain *= scale

    def pt(k, i=1):
        return np.asarray(bones[k + s][i]) * scale

    def link(k):
        return pt(k, 2) - pt(k)

    up = np.array([0.0, 0.0, 1.0])
    out = sign * unit(np.cross(up, tracks[b + "hip"][ix] - tracks[a + "hip"][ix]))
    front = sign * np.cross(out, up)
    neck = tracks[b + "neck"][ix]
    chin = tracks[b + "chin"][ix]
    scale_head = np.linalg.norm(tracks[b + "eyes"][ix] - chin, axis=1)[:, None]
    tucked = np.clip(1.0 - (chin - neck)[:, 2:3] / scale_head, 0.0, 1.0)
    # Forearm travels obliquely. The knuckle line opposes the line of
    # travel, so the leading finger need not cross the middle finger.
    palm = pt("finger3-1") - pt("wrist")
    edge = pt("finger2-1") - pt("finger5-1")
    lead = unit(front - 0.58 * out)
    pointer = unit(lead - 0.65 * up)
    across = unit(up + 0.65 * lead - 0.17 * out)
    H = basis(pointer, across) @ basis(palm, edge).T
    hand = neck + scale_head * (
        (1.01 + 0.61 * tucked) * out - 0.21 * front + (0.19 - 0.16 * tucked) * up
    )
    elbow, wrist, U, F = hinge(
        chain,
        start,
        hand - act(H, palm),
        1.28 * out + 0.78 * up - 0.87 * front,
        rest_pole=[0, 1, 0],
        flex=(0.10, 2.68),
    )
    # Extract true swing/twist on the forearm axis and spread pronation
    # along both bind segments. Avoid leaving all roll for the wrist.
    axis = unit(wrist - elbow)
    delta = Rotation.from_matrix(H @ F.transpose(0, 2, 1)).as_quat()
    twist = 2 * np.arctan2((delta[:, :3] * axis).sum(1), delta[:, 3])
    twist = np.unwrap((twist + np.pi) % (2 * np.pi) - np.pi)

    def rolled(factor):
        return Rotation.from_rotvec(axis * twist[:, None] * factor).as_matrix() @ F

    clav = "clavicle" + s
    R = {
        clav: _world(tracks, actor, bones, clav, ix),
        "upperarm01" + s: U,
        "lowerarm01" + s: rolled(0.27),
        "lowerarm02" + s: rolled(0.87),
        "wrist" + s: H,
    }
    # Thumb opens around the thenar pad, not back toward the wrist.
    A = H
    for i in range(1, 4):
        k = f"finger1-{i}"
        A = _bend(
            A, link(k), unit(act(A, link(k))) + 0.25 * out - 0.27 * front - 0.10 * up
        )
        R[k + s] = A
    anchors = []
    tips = []
    for digit in range(2, 6):
        mc = f"metacarpal{digit - 1}"
        d = digit - 3
        shaft = unit(act(H, link(mc)))
        # Fan the palm itself. Moving only the distal tips collapses
        # neighboring phalanges when the fingers close.
        M = _bend(H, link(mc), shaft - 0.115 * d * across - 0.008 * d * d * out)
        R[mc + s] = M
        p = wrist + act(H, pt(mc) - pt("wrist")) + act(M, link(mc))
        anchors.append(p.copy())
        A = M
        for j in range(3):
            k = f"finger{digit}-{j + 1}"
            v = link(k)
            if digit == 2:
                angle = np.deg2rad(98 - 42 * j)
            else:
                angle = np.deg2rad(39 - 23 * j - 10 * d)
            tangent = np.sin(angle) * front - np.cos(angle) * up
            q = p + np.linalg.norm(v) * tangent
            # Approach the near cylindrical surface tangentially and
            # progressively seat each distal pad against the shell.
            along = ((q - neck) * front).sum(1, keepdims=True) / scale_head
            surface = scale_head * (
                0.67
                - 0.42 * (along - 0.22) ** 2
                + 0.28 * tucked
                + 0.048 * max(0, d)
                + 0.03 * max(0, -d)
            )
            descent = ((q - neck) * out).sum(1, keepdims=True) - surface
            remaining = sum(
                np.linalg.norm(link(f"finger{digit}-{i}")) for i in range(j + 1, 4)
            )
            curl = np.clip(descent / remaining, -0.22, 0.81)
            A = _bend(A, v, np.sqrt(1 - curl**2) * tangent - out * curl)
            R[k + s] = A
            p += act(A, v)
        tips.append(p)
    for k, q in local_keys(bones, R).items():
        if k == clav:
            continue
        key = actor + "_" + k
        if key not in tracks:
            tracks[key] = np.tile([1.0, 0.0, 0.0, 0.0], (len(t), 1))
        if np.dot(tracks[key][ix[0]], q[0]) < 0:
            q = -q
        tracks[key][ix] = q
    for k, v in (
        ("elbow", elbow),
        ("wrist", wrist),
        ("hand", anchors[1]),
        ("tips", tips[1]),
        ("grip", anchors[1] - 0.2 * scale_head * out),
    ):
        if a + k + s not in tracks:
            tracks[a + k + s] = tracks[a + "hand" + s].copy()
        tracks[a + k + s][ix] = v
    return tracks


def stabilize(tracks, rest, *, first=1131, last=1233, actor="A", target="B", side="L"):
    """Fit a stable near-hand grasp with hinge-only distal joints.

    Fit the palm orientation and MCP rays against a transverse neck section.
    Distal interphalangeal joints live in the proximal flexion plane. Solve
    one underlying grip on the median cross-section to avoid frame chatter.
    """
    from scipy.optimize import least_squares

    t = tracks["time"]
    ix = np.flatnonzero((t >= first) & (t <= last))
    if side not in ("L", "R") or not len(ix) or actor == target:
        raise ValueError("Invalid grip segment")
    a, b = actor + ":", target + ":"
    s = "." + side
    bones = rest["bones"]
    S = tracks[a + "shoulder" + s][ix]
    scale = np.median(
        np.linalg.norm(tracks[a + "elbow" + s][ix] - S, axis=1)
    ) / np.linalg.norm(
        np.subtract(bones["upperarm01" + s][1], bones["lowerarm01" + s][1])
    )

    def pt(bone, n=1):
        return np.asarray(bones[bone + s][n]) * scale

    P = pt("finger3-1") - pt("wrist")
    E = pt("finger2-1") - pt("finger5-1")
    mc = ["metacarpal" + str(k) for k in range(1, 5)]
    digits = [[f"finger{k}-{j}" for k in range(2, 6)] for j in range(1, 4)]
    lengths = np.array(
        [[np.linalg.norm(pt(k, 2) - pt(k)) for k in row] for row in digits]
    )
    roots = np.array([pt(k) - pt("wrist") for k in mc])
    rays = np.array([pt(k, 2) - pt(k) for k in mc])
    sign = 1 if side == "L" else -1
    up = np.broadcast_to([0.0, 0.0, 1.0], S.shape)
    Y = unit(np.cross(up, tracks[b + "hip"][ix] - tracks[a + "hip"][ix]))
    X = np.cross(Y, up)
    space = np.stack([X, Y, up], axis=-1)
    center = tracks[b + "neck"][ix]
    W = tracks[a + "wrist" + s][ix]
    H = _world(tracks, actor, bones, "wrist" + s, ix)
    pose = space.transpose(0, 2, 1) @ H
    mid = len(ix) // 2
    origin = act(space.transpose(0, 2, 1), W - center)
    size = float(
        np.median(
            np.linalg.norm(tracks[b + "chin"][ix] - tracks[b + "eyes"][ix], axis=1)
        )
    )
    local = basis(P, E)
    # A radial view offset from the open side captures the hand/palm overlap.
    screen = unit(np.array([-0.83, 0.56 * sign, -0.16]))
    upview = unit(np.array([-0.14, 0.2 * sign, 1.0]))

    def forward(q):
        roll, pitch, yaw = q[:3]
        mc_angle, abduct, bend, curl, twist = q[3:].reshape(5, 4) * np.pi / 180
        Q = (
            local
            @ Rotation.from_euler(
                "xyz", [roll * sign, pitch * sign, yaw], degrees=True
            ).as_matrix()
            @ local.T
        )
        hand = pose[mid] @ Q
        m = Rotation.from_rotvec(mc_angle[:, None] * local[:, 2]).as_matrix()
        base = origin[mid] + act(hand, roots + act(m, rays))
        ctrl = Rotation.from_rotvec(abduct[:, None] * local[:, 2]).as_matrix()
        ctrl = (
            ctrl @ Rotation.from_rotvec(twist[:, None] * local[:, 0] * sign).as_matrix()
        )
        before = hand @ ctrl @ local
        theta = np.array([bend, bend + curl, bend + curl * 1.58])
        lines = (
            before[None, :, :, 0] * np.cos(theta)[:, :, None]
            + sign * before[None, :, :, 2] * np.sin(theta)[:, :, None]
        )
        points = np.concatenate(
            [base[None], base[None] + np.cumsum(lines * lengths[:, :, None], axis=0)]
        )
        return Q, m, lines, points, ctrl

    x0 = np.r_[
        16,
        7,
        -2,
        3,
        0,
        -2,
        -4,
        20,
        -6,
        -10,
        -17,
        6,
        11,
        12,
        15,
        46,
        28,
        29,
        33,
        14,
        1,
        -1,
        -3,
    ]
    lo = np.r_[
        -12,
        -8,
        -12,
        -3,
        -4,
        -6,
        -9,
        5,
        -16,
        -22,
        -28,
        0,
        0,
        0,
        0,
        28,
        15,
        16,
        18,
        -14,
        -10,
        -12,
        -14,
    ]
    hi = np.r_[
        35,
        17,
        9,
        7,
        4,
        4,
        4,
        30,
        6,
        5,
        1,
        27,
        46,
        49,
        55,
        72,
        52,
        60,
        62,
        26,
        13,
        10,
        10,
    ]
    sd = np.r_[
        15,
        9,
        9,
        np.full(4, 4.0),
        np.full(4, 10.0),
        np.full(4, 12.0),
        np.full(4, 14.0),
        np.full(4, 9.0),
    ]

    def residual(q):
        _, _, line, p, _ = forward(q)
        x = p[:, :, 0] / size
        height = p[:, :, 2] / size
        shell = size * (
            0.56
            - 0.61 * np.maximum(0, 0.19 - x) ** 2
            + 0.20 * np.maximum(0, height - 0.18)
            + 0.093 * np.maximum(0, x / 0.35)
        )
        gap = p[:, :, 1] * sign - shell
        dx = np.diff(p @ screen, axis=1)
        dist = np.linalg.norm(np.diff(p, axis=1), axis=-1)
        return np.r_[
            (q - x0) / sd,
            np.minimum(0, gap - 0.008).ravel() / 0.002,
            (gap[-1] - [0.010, 0.008, 0.009, 0.011]) / [0.004, 0.004, 0.007, 0.010],
            np.minimum(0, dx[1:] - 0.023).ravel() / 0.0035,
            np.minimum(0, dist - 0.021).ravel() / 0.0025,
            ((line[:, 1:] @ screen) - 0.14).ravel() / 0.24,
            np.maximum(0, line[:, 1:] @ upview + 0.67).ravel() / 0.16,
            (line[:, 0] @ upview - [-0.06, -0.79, -0.92]) / 0.23,
            (line[:, 0] @ screen - [-0.91, -0.33, 0.19]) / 0.21,
            (p[0, 1] - (origin[mid] + pose[mid] @ P)) / 0.018,
        ]

    q = least_squares(residual, x0, bounds=(lo, hi), max_nfev=55, ftol=1e-5).x
    Q, M, lines, points, ctrl = forward(q)
    wrist = H @ Q
    forearm = "lowerarm02" + s
    R = {forearm: _world(tracks, actor, bones, forearm, ix), "wrist" + s: wrist}
    for d, k in enumerate(mc):
        R[k + s] = wrist @ M[d]
    anchors = W[:, None, :] + act(wrist[:, None, :, :], roots + act(M, rays))
    tips = anchors.copy()
    for i, row in enumerate(digits):
        for d, k in enumerate(row):
            link = pt(k, 2) - pt(k)
            direction = pose[mid].T @ lines[i, d]
            R[k + s] = H @ basis(direction, Q @ ctrl[d] @ E) @ basis(link, E).T
            tips[:, d] += act(R[k + s], link)
    for k, v in local_keys(bones, R).items():
        if k == forearm:
            continue
        key = actor + "_" + k
        if key not in tracks:
            tracks[key] = np.tile([1.0, 0.0, 0.0, 0.0], (len(t), 1))
        if np.dot(tracks[key][ix[0]], v[0]) < 0:
            v = -v
        tracks[key][ix] = v
    tracks[a + "grip" + s][ix] += anchors[:, 1] - tracks[a + "hand" + s][ix]
    tracks[a + "hand" + s][ix] = anchors[:, 1]
    tracks[a + "tips" + s][ix] = tips[:, 1]
    return tracks
