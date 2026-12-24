"""Position-driven retargeting for CMU MotionBuilder walks. Metres, Z up."""

import numpy as np


def read_bvh(path, fps=24, *, structure=False):
    from scipy.spatial.transform import Rotation
    from scipy.ndimage import gaussian_filter1d
    from io import StringIO

    header, body = path.read_text().split("MOTION")
    parents = {}
    offset = {}
    stack = []
    for line in header.splitlines():
        tokens = line.split()
        if not tokens:
            continue
        op = tokens[0]
        if op in ("ROOT", "JOINT", "End"):
            key = tokens[1] if op != "End" else stack[-1] + "End"
            parents[key] = stack[-1] if stack else None
            stack.append(key)
        elif op == "}":
            stack.pop()
        elif op == "OFFSET":
            offset[key] = np.array(tokens[1:], float)
        elif op == "CHANNELS":
            if tokens[2:] != (
                ["Xposition", "Yposition", "Zposition"] if not parents[key] else []
            ) + ["Zrotation", "Yrotation", "Xrotation"]:
                raise ValueError("Expected CMU ZYX channels")
    n, dt, data = body.strip().split("\n", 2)
    hz = round(1 / float(dt.split()[-1]))
    x = np.loadtxt(StringIO(data))
    if len(x) != int(n.split()[-1]) or hz % fps:
        raise ValueError("Frame count or sample rate")
    step = hz // fps
    x[1:, 3:] = np.unwrap(x[1:, 3:], axis=0, period=360)
    x = gaussian_filter1d(x[1:], step * 0.35, axis=0)[::step]
    r = {}
    p = {}
    col = 3
    basis = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])
    for k, parent in parents.items():
        prev = r[parent] if parent else basis
        p[k] = p[parent] + prev @ offset[k] if parent else x[:, :3] @ basis.T
        if not k.endswith("End"):
            r[k] = (
                prev
                @ Rotation.from_euler(
                    "ZYX", x[:, col : col + 3], degrees=True
                ).as_matrix()
            )
            col += 3
    if col != x.shape[1]:
        raise ValueError("Channel count mismatch")
    return (p, r, parents, offset) if structure else (p, r)


def carrier(obj, rig):
    import bpy

    pb = rig.pose.bones
    bpy.context.view_layer.update()
    skin = np.array(
        [
            v.co[:]
            for v in obj.evaluated_get(
                bpy.context.evaluated_depsgraph_get()
            ).data.vertices
        ]
    )
    return dict(
        skin=skin,
        hands=np.array(
            [
                (
                    pb["hand_fk." + s].bone.tail_local
                    - pb["hand_fk." + s].bone.head_local
                )[:]
                for s in "LR"
            ]
        ),
        legs=np.array(
            [
                [
                    pb[k + "_fk." + s].bone.head_local[:]
                    for k in ("thigh", "shin", "foot", "toe")
                ]
                for s in "LR"
            ]
        ),
        arms=np.array(
            [
                [
                    pb[k + "." + s].bone.head_local[:]
                    for k in ("shoulder", "upper_arm_fk", "forearm_fk", "hand_fk")
                ]
                for s in "LR"
            ]
        ),
    )


def windows(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def anchor(path, local, active):
    """Integrate zero tangential velocity at the current rocker contact."""
    from scipy.interpolate import PchipInterpolator

    fixed = path.copy()
    known = []
    for a, b in windows(active):
        segments = local[a:b]
        pair = segments[1:] + segments[:-1]
        ids = pair[:, :, 2].argmin(1)
        move = np.diff(segments, axis=0)[np.arange(len(ids)), ids, :2]
        steps = np.vstack([np.zeros(2), -move.cumsum(0)])
        fixed[a:b, :2] = steps + np.median(path[a:b, :2] - steps, axis=0)
        known.extend(range(a, b))
    if len(known) > 1:
        correction = fixed[known, :2] - path[known, :2]
        f = PchipInterpolator(known, correction)
        fixed[:, :2] = path[:, :2] + f(
            np.clip(np.arange(len(path)), known[0], known[-1])
        )
    return fixed


def planted_heading(yaw, flat):
    """Hold heading during flat contacts, blending back to capture during swing."""
    from scipy.interpolate import PchipInterpolator

    yaw = np.unwrap(np.asarray(yaw, float))
    corrected = yaw.copy()
    keys = np.zeros(len(yaw), bool)
    for a, b in windows(flat):
        if b - a >= 2:
            corrected[a:b] = np.median(yaw[a:b])
            keys[a:b] = True
    if not keys.any():
        return yaw
    for a, b in windows(~keys):
        if b - a > 2:
            keys[(a + b) // 2] = True
    keys[[0, -1]] = True
    idx = np.flatnonzero(keys)
    return yaw + PchipInterpolator(idx, corrected[idx] - yaw[idx])(np.arange(len(yaw)))


def sole_offsets(skin, ankle, ball, F, T, j):
    x = skin[
        (skin[:, 2] < skin[:, 2].min() + 0.05) & (skin[:, 0] * (1 - 2 * j) > 0)
    ]
    local = (x - ankle) @ F.transpose(0, 2, 1)
    mask = x[:, 1] < ball[1]
    local[:, mask] = (x[mask] - ball) @ T.transpose(0, 2, 1) + (F @ (ball - ankle))[
        :, None
    ]
    return local


def retarget(p, r, rest, fps=24, *, lock_flat=False, running=False):
    from scipy.ndimage import gaussian_filter1d as smooth
    from .stance import basis, hinge, _unit
    from .paired_motion import plant_height
    from .shoulder_motion import rotation

    legs, arms, skin = rest["legs"], rest["arms"], rest["skin"]
    hip = legs[:, 0].mean(0)
    sizes = np.linalg.norm(np.diff(legs[:, :3], axis=1), axis=2).sum(1)
    source = (p["LeftUpLeg"] + p["RightUpLeg"]) / 2
    scale = sizes.mean() / sum(
        np.linalg.norm(p["Left" + a][0] - p["Left" + b][0])
        for a, b in [("Leg", "Foot"), ("UpLeg", "Leg")]
    )

    def rot(k):
        return r[k][:, :, [0, 2, 1]] * np.array([1, -1, 1])

    C = rot("Hips")
    chest = rot("Spine1")
    root = source * scale
    offset = np.r_[root[0, :2], 0]
    root -= offset
    rel = (legs[:, 0] - hip) @ C.transpose(0, 2, 1)
    data = dict(rotation=C, hip=hip, chest=chest, head=rot("Head"))
    flags = []
    raw = []
    soles = []
    pitches = []
    feet = []
    flat = []
    for j, side in enumerate(("Left", "Right")):
        tag = side[0]
        ankle, ball = legs[j, 2:]
        foot = p[side + "Foot"] * scale - offset
        toe = p[side + "ToeBase"] * scale - offset

        speed = np.linalg.norm(np.gradient(toe, axis=0), axis=1) * fps
        quiet = speed <= np.percentile(speed, 25)
        score = np.minimum(
            speed, np.linalg.norm(np.gradient(foot, axis=0), axis=1) * fps
        )
        raw.append(score)
        contact = score < 0.63
        if running:
            contact |= (score < 1.3) & (toe[:, 2] < np.median(toe[quiet, 2]) + 0.033)
        R = rot(side + "Foot")
        yaw = np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
        pitch = np.arcsin(_unit(foot - toe)[:, 2])
        pitch -= np.median(pitch[quiet])
        pitch = np.sign(pitch) * np.maximum(abs(pitch) - 0.035, 0)
        if lock_flat:
            yaw = planted_heading(
                yaw, contact if running else contact & (abs(pitch) < 0.01)
            )
        turn = rotation([0, 0, 1], yaw)
        pitches.append(pitch)
        F = turn @ rotation([1, 0, 0], pitch)
        T = turn @ rotation(
            [1, 0, 0],
            np.where(pitch > 0, pitch * np.clip((speed - 0.2) / 1.4, 0, 1), pitch),
        )
        data["foot" + tag] = F
        data["toe" + tag] = T
        data["yaw" + tag] = turn
        local = sole_offsets(skin, ankle, ball, F, T, j)
        soles.append(local)
        flat.append(foot[:, 2] - np.median(foot[quiet, 2]) + ankle[2])
        feet.append(foot)
        flags.append(contact)
        # Retain measured arm directions in the turning torso frame.
        for k, (a, b) in enumerate([("Arm", "ForeArm"), ("ForeArm", "Hand")]):
            line = p[side + b] - p[side + a]
            target = arms[j, k + 2] - arms[j, k + 1]
            data[("upper", "lower")[k] + tag] = (
                basis(line, chest[:, :, 0]) @ basis(target, [1, 0, 0]).T
            )
        data["hand" + tag] = (
            data["lower" + tag]
            @ rot(side + "ForeArm").transpose(0, 2, 1)
            @ rot(side + "Hand")
        )
        if "hands" in rest:
            # Fit palm direction in the target hand frame, suppress marker wrist flick.
            v = _unit(p[side + "HandIndex1"] - p[side + "Hand"])
            fore = _unit(p[side + "Hand"] - p[side + "ForeArm"])
            data["hand" + tag] = (
                basis(0.62 * fore + 0.38 * v, chest[:, :, 0])
                @ basis(rest["hands"][j], [1, 0, 0]).T
            )
    active = np.stack(flags, 1)
    if not running:
        active[np.arange(len(root)), np.argmin(raw, axis=0)] = True
    floor = skin[:, 2].min()
    for j in range(2):
        f = anchor(feet[j], soles[j], active[:, j])
        minimum = floor - soles[j][:, :, 2].min(1)
        clearance = np.maximum(0, flat[j] - minimum)
        if running:
            for a, b in windows(~active[:, j]):
                if a and b < len(f):
                    phase = np.arange(1, b - a + 1) / (b - a + 1)
                    clearance[a:b] = np.maximum(
                        clearance[a:b], 0.022 * np.sin(np.pi * phase)
                    )
        f[:, 2] = minimum + np.where(active[:, j], 0, clearance)
        feet[j] = f
    feet = np.stack(feet, 1)
    # Estimate hip height from measured knee flexion on the loaded side.
    heights = []
    for j, side in enumerate(("Left", "Right")):
        d = np.linalg.norm(p[side + "UpLeg"] - p[side + "Foot"], axis=1) * scale
        horizontal = np.linalg.norm(
            root[:, :2] + rel[:, j, :2] - feet[:, j, :2], axis=1
        )
        heights.append(
            feet[:, j, 2] - rel[:, j, 2] + np.sqrt(np.maximum(0, d * d - horizontal**2))
        )
    supported = active.any(1)
    if not supported.any():
        raise ValueError("No detected stance")
    z = (np.stack(heights, 1) * active).sum(1) / np.maximum(1, active.sum(1))
    if running:
        from .paired_motion import flight

        estimated = root[:, 2] + np.median((z - root[:, 2])[supported])
        for a, b in windows(~supported):
            if a and b < len(z):
                duration = (b - a + 1) / fps
                z[a:b] = [
                    flight(z[a - 1], z[b], i / (b - a + 1), duration)
                    for i in range(1, b - a + 1)
                ]
            else:
                z[a:b] = estimated[a:b]
        z = 0.55 * z + 0.45 * estimated
    root[:, 2] = smooth(z, 0.9)
    for i, x in enumerate(root):
        x[2] = plant_height(x, rel[i], feet[i], sizes - 0.0006)
    if running:
        # Keep the reach upper bound while smoothing sharp isolated stance changes.
        for _ in range(2):
            root[:, 2] = np.minimum(root[:, 2], smooth(root[:, 2], 0.7))
    for j, side in enumerate(("Left", "Right")):
        tag = side[0]
        a, b, c = legs[j, :3]
        axis = _unit(c - a)
        bend = b - a - axis * ((b - a) @ axis)
        pole = data["yaw" + tag] @ np.array([0, -1.0, 0])
        _, _, data["thigh" + tag], data["shin" + tag] = hinge(
            legs[j, :3], root + rel[:, j], feet[:, j], pole, rest_pole=bend
        )
    speed = np.linalg.norm(np.gradient(root[:, :2], axis=0), axis=1) * fps
    for side in "LR":
        load = np.clip((speed - 1.0) / 2.0, 0, 1)
        flex = 1 - (data["lower" + side][:, :, 2] * data["upper" + side][:, :, 2]).sum(
            1
        )
        data["grip" + side] = smooth(
            np.clip(0.75 * load + 0.25 * flex, 0, 1), 0.11 * fps
        )
    return dict(
        data, root=root, active=active, pitch=np.stack(pitches, 1), feet=feet, fps=fps
    )


def bake(rig, take):
    """Frame one registers the carrier. Play frames two onward."""
    import bpy
    from .rigify_fit import world_fk
    from .stride import apply
    from .blender_motion import _linear

    scene = bpy.context.scene
    rig.animation_data_create()
    if rig.animation_data.action:
        rig.animation_data.action.use_fake_user = True
    rig.animation_data.action = bpy.data.actions.new("Captured locomotion")
    scene.render.fps = int(take["fps"])
    scene.render.fps_base = 1
    scene.frame_start = 1
    scene.frame_end = len(take["root"]) + 1
    plan = dict(take)
    plan["controls"] = {
        s: tuple(take[k + s] for k in ("thigh", "shin", "foot", "toe")) for s in "LR"
    }
    groups = [
        {"chest": "chest"},
        {
            "head": "head",
            **{"shoulder." + s: "chest" for s in "LR"},
            **{"DEF-scapula." + s: "chest" for s in "LR"},
        },
    ] + [
        {k + "_fk." + s: v + s for s in "LR"}
        for k, v in zip(("upper_arm", "forearm", "hand"), ("upper", "lower", "hand"))
    ]
    prev = {}
    scene.frame_set(1)
    for k in [
        "torso",
        *[a + "_fk." + s for a in ("thigh", "shin", "foot", "toe") for s in "LR"],
        *[a for g in groups for a in g],
    ]:
        pb = rig.pose.bones[k]
        pb.rotation_mode = "QUATERNION"
        pb.keyframe_insert("rotation_quaternion", frame=1)
    for k in ("torso", "DEF-scapula.L", "DEF-scapula.R"):
        rig.pose.bones[k].keyframe_insert("location", frame=1)
    for i in range(len(take["root"])):
        f = i + 2
        scene.frame_set(f)
        apply(rig, plan, i, f, prev)
        for g in groups:
            shifts = {}
            if "head" in g:
                spine = rig.pose.bones["ORG-spine.003"]
                mat = np.array(spine.matrix @ spine.bone.matrix_local.inverted())
                for side in "LR":
                    k = "DEF-scapula." + side
                    x = np.array(rig.pose.bones[k].bone.head_local)
                    shifts[k] = mat[:3, :3] @ x + mat[:3, 3] - x
            world_fk(rig, {k: take[v][i] for k, v in g.items()}, f, prev, shifts)
    _linear(rig.animation_data.action)
    scene.frame_set(1)


def locomotion_features(take, horizons=(0.2, 0.4, 0.6)):
    """Yaw and translation invariant motion matching rows. Exclude incomplete futures."""
    root = take["root"]
    fps = float(take["fps"])
    steps = np.rint(np.array(horizons) * fps).astype(int)
    if not len(steps) or min(steps) < 1 or max(steps) >= len(root) - 1:
        raise ValueError("Need a clip longer than the search horizon")
    n = len(root) - max(steps)
    right = take["rotation"][:, :, :2][:, :2, 0]
    right = right / np.linalg.norm(right, axis=1, keepdims=True)
    forward = np.stack([right[:, 1], -right[:, 0]], 1)
    axes = np.stack([right[:n], forward[:n]], 2)
    feet = take["feet"]
    velocity = np.gradient(feet, axis=0) * fps

    def local(a):
        return a[:n, :, :2] @ axes

    pose = np.concatenate(
        [
            local(feet - root[:, None]),
            feet[:n, :, 2:],
            local(velocity),
            velocity[:n, :, 2:],
        ],
        2,
    )
    path = np.stack([(root[k : k + n, :2] - root[:n, :2]) for k in steps], 1) @ axes
    facing = np.stack([forward[k : k + n] for k in steps], 1) @ axes
    return dict(pose=pose, travel=path, facing=facing, contact=take["active"][:n])


def match(rows, pose, travel, facing, contact, *, weights=(1.0, 1.0, 1.0)):
    """Return closest frame under a hard planted-foot constraint. No transition synthesis."""
    ok = (rows["contact"] == contact).all(axis=1)
    if not ok.any():
        raise ValueError("No compatible support phase")
    costs = np.zeros(len(ok))
    for k, q, w in zip(
        ("pose", "travel", "facing"), (pose, travel, facing), weights, strict=True
    ):
        x = rows[k]
        if np.shape(q) != x.shape[1:] or not np.isfinite(q).all() or w < 0:
            raise ValueError(k)
        costs += w * np.mean(
            ((x - q) / np.maximum(0.05, x.std(axis=0))) ** 2, axis=(1, 2)
        )
    return int(np.argmin(np.where(ok, costs, np.inf)))


def shape_hands(obj, take, *, animated=False):
    """Rest flexion is present during collision checks. Add the speed response after skin fitting."""
    import bpy
    from .blender_motion import _linear

    keys = obj.data.shape_keys
    base = np.array([v.co[:] for v in keys.key_blocks[0].data])
    for side in "LR":
        delta = take[side + "rest"]
        if animated:
            delta = take[side + "run"] - delta
        if delta.shape != base.shape:
            raise ValueError("Hand carrier mismatch")
        key = obj.shape_key_add(
            name=("Grip " if animated else "Relax ") + side, from_mix=False
        )
        key.data.foreach_set("co", np.ascontiguousarray(base + delta, "f").ravel())
        if animated:
            for i, x in enumerate(take["grip" + side]):
                key.value = float(x)
                key.keyframe_insert("value", frame=i + 2)
        else:
            key.value = 1
    if animated:
        _linear(keys.animation_data.action)
    obj.data.update()
    bpy.context.view_layer.update()
