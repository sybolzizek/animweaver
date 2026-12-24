"""Redistribute the extension of an articulated spine while preserving distal contact.

Coordinates follow partner_motion.  Curves are observations on the source clock.
No camera or specific paired action is required.
"""

import numpy as np


def articulate(tracks, rest, curve, *, actor="A", free=None):
    """Keys (time, extension degrees, yaw degrees, rib expansion, abdominal brace).
    Positive extension opens the upper chest. The pelvis, planted legs, gaze
    direction and wrists are held. A free-arm influence of one carries both
    wrists with the chest. Return envelope weights and IK residuals.
    """
    from scipy.spatial.transform import Rotation
    from scipy.interpolate import PchipInterpolator
    from .body_tasks import origins, act, local_keys
    from .foreshorten import _world
    from .hand_arc import _skeleton
    from .partner_motion import unit
    from .stance import hinge

    seq = np.asarray(curve, float)
    if (
        seq.ndim != 2
        or seq.shape[1] != 5
        or len(seq) < 2
        or not np.isfinite(seq).all()
        or np.any(np.diff(seq[:, 0]) <= 0)
        or np.max(abs(seq[:, 1:3])) > 32
        or np.any(abs(seq[:, 3:] - 0.5) > 0.5)
    ):
        raise ValueError("Expected ordered extension/turn and bounded 0..1 loads")
    clock = np.asarray(tracks["time"], float)
    if free is None:
        free = np.zeros(len(clock))
    free = np.asarray(free, float)
    if (
        free.shape != clock.shape
        or not np.isfinite(free).all()
        or np.any(abs(free - 0.5) > 0.5)
    ):
        raise ValueError("Expected free-arm influence on the source clock")
    weights = np.zeros((len(clock), 4))
    valid = (clock >= seq[0, 0]) & (clock <= seq[-1, 0])
    weights[valid] = PchipInterpolator(seq[:, 0], seq[:, 1:])(clock[valid])
    ix = np.flatnonzero(np.any(weights[:, :2] != 0.0, axis=1))
    errors = np.zeros((len(clock), 2))
    if not len(ix):
        return weights, errors
    b = _skeleton(rest)
    src = _world(tracks, actor, b, ix)
    origin = tracks[actor + "_move"][ix] * rest["scale"]
    before = origins(b, src, origin)
    ext, turn = weights[ix, :2].T
    rot = src.copy()
    spine = ["spine%02d" % i for i in range(5, 0, -1)]
    lengths = np.array([np.linalg.norm(b[n][2] - b[n][1]) for n in spine])
    # Weight by segment length. A lumbar counter-curve brings the ribs forward
    # before the upper thorax opens. Avoid swinging the whole spine like a stick.
    t = (lengths.cumsum() - 0.5 * lengths) / lengths.sum()
    profile = t - np.average(t, weights=lengths)
    profile /= profile[-1]
    for n, ratio, u in zip(spine, profile, t / t[-1]):
        rot[n] = (
            src[n]
            @ Rotation.from_euler(
                "xz", np.c_[-ext * ratio, turn * u], degrees=True
            ).as_matrix()
        )
    shift = rot["spine01"] @ src["spine01"].transpose(0, 2, 1)
    for n, w in [("neck01", 0.72), ("neck02", 0.47), ("neck03", 0.24)]:
        rot[n] = (
            Rotation.from_rotvec(
                w * Rotation.from_matrix(shift).as_rotvec()
            ).as_matrix()
            @ src[n]
        )
    for suffix in (".L", ".R"):
        key = "clavicle" + suffix
        rot[key] = shift @ src[key]
    after = origins(b, rot, origin)
    follow = Rotation.from_rotvec(
        free[ix, None] * Rotation.from_matrix(shift).as_rotvec()
    ).as_matrix()

    def swing(u, v):
        a, b = unit(u), unit(v)
        axis = np.cross(a, b)
        theta = np.arctan2(np.linalg.norm(axis, axis=1), (a * b).sum(1))
        return Rotation.from_rotvec(
            axis * (theta / np.maximum(1e-12, np.linalg.norm(axis, axis=1)))[:, None]
        ).as_matrix()

    # Hinge uses the actual previous two-link span (can include a twisted
    # secondary forearm) instead of assuming a perfectly straight bind pose.
    goals = {}
    for s in (".L", ".R"):
        a, e, w = [k + s for k in ("upperarm01", "lowerarm01", "wrist")]
        root = after[a]
        offset = before[w] - before[a]
        goal = before[a] + (root - before[a]) * free[ix, None] + act(follow, offset)
        goals[s] = goal
        rot[w] = follow @ src[w]
        pole = act(follow, before[e] - before[a])
        chain = np.asarray([b[n][1] for n in (a, e, w)])
        joint, _, _, _ = hinge(
            chain, root, goal, pole, rest_pole=[0, 1, 0], flex=(0.04, 2.90)
        )
        # Correct secondary segment length using the projected elbow circle.
        axis = unit(goal - root)
        length = np.linalg.norm(goal - root, axis=1)
        humerus = np.linalg.norm(pole, axis=1)
        radius = np.linalg.norm(before[w] - before[e], axis=1)
        along = (length**2 + humerus**2 - radius**2) / (2 * np.maximum(length, 1e-6))
        offset = joint - root
        up = unit(offset - axis * np.sum(axis * offset, axis=1, keepdims=True))
        mid = (
            root
            + axis * np.clip(along, -humerus, humerus)[:, None]
            + up * np.sqrt(np.maximum(0.0, humerus**2 - along**2))[:, None]
        )
        rot[a] = swing(before[e] - before[a], mid - root) @ src[a]
        delta = swing(before[w] - before[e], goal - mid)
        for n in (e, "lowerarm02" + s):
            rot[n] = delta @ src[n]
    keys = local_keys(b, rot)
    for n, v in keys.items():
        if not n.startswith(
            ("spine", "neck", "head", "upperarm", "lowerarm", "wrist", "clavicle")
        ):
            continue
        chan = tracks[actor + "_" + n]
        chan[ix] = v * np.where(np.sum(chan[ix] * v, axis=1, keepdims=True) < 0, -1, 1)
    final = _world(tracks, actor, b, ix)
    p = origins(b, final, origin)
    for j, s in enumerate((".L", ".R")):
        wrist = "wrist" + s
        errors[ix, j] = np.linalg.norm(p[wrist] - goals[s], axis=1)
        for tag, key in (
            ("shoulder", "upperarm01"),
            ("elbow", "lowerarm01"),
            ("wrist", "wrist"),
            ("hand", "finger3-1"),
        ):
            name = actor + ":" + tag + s
            if name in tracks:
                tracks[name][ix] += p[key + s] - before[key + s]
        # A free wrist changes orientation. Its non-skeletal markers share
        # the same rigid transform until a later digit solve updates the tip.
        for tag in ("tips", "grip"):
            name = actor + ":" + tag + s
            if name in tracks:
                tracks[name][ix] = p[wrist] + act(
                    follow, tracks[name][ix] - before[wrist]
                )
    for k, n in (
        ("eyes", "head"),
        ("chin", "head"),
        ("temple", "head"),
        ("brow", "head"),
        ("neck", "neck02"),
        ("core", "spine01"),
        ("chest", "spine01"),
        ("back", "spine01"),
        ("ribs", "spine02"),
    ):
        name = actor + ":" + k
        if name in tracks:
            tracks[name][ix] = p[n] + act(
                final[n] @ src[n].transpose(0, 2, 1), tracks[name][ix] - before[n]
            )
    return weights, errors


def attach(body, rig, loads):
    """Animated, rest-relative costal and abdominal correctives on an MH carrier."""
    from .mh_identity import rectus
    from .blender_motion import _linear

    loads = np.asarray(loads, float)
    if (
        loads.ndim != 2
        or loads.shape[1] != 2
        or not np.isfinite(loads).all()
        or np.max(abs(loads - 0.5)) > 0.501
    ):
        raise ValueError("Two unit loads per exposure required")
    transform = body.matrix_world.inverted() @ rig.matrix_world
    bones = {
        k.name: (
            None,
            np.array(transform @ k.head_local),
            np.array(transform @ k.tail_local),
        )
        for k in rig.data.bones
    }
    keys = body.data.shape_keys.key_blocks
    probe = body.shape_key_add(name="Torso fit", from_mix=True)
    p = np.array([v.co[:] for v in probe.data])
    body.shape_key_remove(probe)
    base = np.array([v.co[:] for v in keys[0].data])
    low = bones["spine04"][1]
    H = bones["spine01"][1][2] - low[2]
    x, y, z = ((p - low) / H).T
    u = np.abs(x)

    def fade(v):
        q = np.clip(v, 0, 1)
        return q * q * (3 - 2 * q)

    def bell(v):
        return np.exp(-v * v)

    torso = {
        g.index
        for g in body.vertex_groups
        if g.name.startswith(("spine", "breast", "clavicle"))
    }
    skin = np.array(
        [
            sum(g.weight for g in v.groups if g.group in torso)
            for v in body.data.vertices
        ]
    )
    gate = (
        skin
        * fade((-y - 0.19) * 5)
        * fade((0.66 - u) * 6)
        * fade((1.62 - z) * 5)
        * fade(z * 7)
    )
    rib = bell((z - 0.94) / 0.39)
    costal = bell((z - 0.80 + 0.76 * (u - 0.19)) / 0.135) * bell((u - 0.29) / 0.17)
    pec = bell((z - 1.08 - 0.2 * (u - 0.22) ** 2) / 0.175) * bell((u - 0.225) / 0.205)
    linea = bell(x / 0.035)
    flare = np.zeros_like(p)
    flare[:, 1] = (
        -H * gate * (0.045 * rib + 0.031 * costal + 0.032 * pec - 0.014 * linea * rib)
    )
    flare[:, 0] = H * gate * x * 0.066 * bell((z - 0.87) / 0.35)
    flare[:, 2] = H * gate * 0.021 * pec
    core = rectus(p, bones) * skin[:, None]
    oblique = bell((u - 0.344 - 0.12 * z) / 0.094) * bell((z - 0.43) / 0.34)
    core[:, 1] -= H * gate * (0.036 * oblique + 0.014 * bell((z - 0.49) / 0.31))
    core[:, 0] += (
        H * gate * (0.018 * oblique - 0.033 * bell((z - 0.29) / 0.20)) * np.tanh(x * 9)
    )
    result = {}

    def add(name, coords, values):
        if name in keys:
            raise ValueError("Corrective already attached")
        block = body.shape_key_add(name=name, from_mix=False)
        block.data.foreach_set("co", (base + coords).astype("f").ravel())
        for i, v in enumerate(values, 1):
            block.value = float(v)
            block.keyframe_insert(data_path="value", frame=i)
        result[name] = round(float(np.max(np.linalg.norm(coords, axis=1)) * 1000), 2)

    add("AW | Thoracic expansion", flare, loads[:, 0])
    add("AW | Abdominal pressure", core, loads[:, 1])
    for name, amount, col in (
        ("torso-muscle-pectoral", 0.35, 0),
        ("stomach-tone", 0.43, 1),
        ("torso-vshape", 0.14, 0),
    ):
        if name not in keys:
            continue
        k = keys[name]
        value = k.value
        for i, load in enumerate(loads[:, col], 1):
            k.value = min(k.slider_max, value + amount * load)
            k.keyframe_insert(data_path="value", frame=i)
    _linear(body.data.shape_keys.animation_data.action)
    return result
