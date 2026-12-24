"""Plan an arm sweep in chest coordinates, balancing registered attachments against a kinematic prior."""

import numpy as np
from .soft_motion import glide, smooth
from .full_body import _rot
from .section_map import section_values


def rotation(axis, angle):
    x = np.asarray(angle, float)
    a = np.broadcast_to(np.asarray(axis, float), x.shape + (3,))
    return _rot((a * x[..., None]).reshape(-1, 3))[0].reshape(x.shape + (3, 3))


def _apply(matrix, p):
    return (matrix @ np.asarray(p)[..., None])[..., 0]


def _affine(R, src, dst):
    return np.concatenate((R, (dst - _apply(R, src))[..., None]), axis=-1)


def effort(tendons, palette):
    """Squared fractional span change of each weighted pair of section ends."""
    moments = np.asarray(tendons, float)
    rest = np.linalg.norm(np.diff(moments.sum(2)[:, :, :3], axis=1)[:, 0], axis=1)
    if not np.isfinite(rest).all() or (rest < 1e-6).any():
        raise ValueError("Invalid tendon endpoints")
    span = np.einsum(
        "...bij,mbj->...mi", palette, moments[:, 1] - moments[:, 0], optimize=True
    )
    return ((np.linalg.norm(span, axis=-1) / rest - 1) ** 2).mean(-1)


def solve(chain, blade, tendons, angles, *, advance=0.0, slope=0.0, feedback=1.0):
    """Radians per sample: elevation from rest, plane from lateral toward front, elbow bend, axial turn.
    Return absolute chest-space rotations, shoulder center and blade displacement. Gains are motion priors.
    """
    c, h, e, w = np.asarray(chain, float)
    center, tip = np.asarray(blade, float)
    motion = np.asarray(angles, float)
    if (
        motion.ndim != 2
        or motion.shape[1] != 4
        or not len(motion)
        or not all(
            np.isfinite(a).all()
            for a in (chain, blade, angles, advance, slope, feedback)
        )
        or feedback < 0
    ):
        raise ValueError("Invalid motion")
    lift, plane, bend, roll = motion.T
    if np.any((lift < 0) | (lift > np.pi) | (bend < 0) | (bend > np.radians(150))):
        raise ValueError("Out of reach angle domain")
    sign = np.sign(h[0] - c[0])
    if not sign or np.linalg.norm(center - tip) < 1e-6:
        raise ValueError("Invalid shoulder landmarks")
    axes = np.column_stack(
        [-np.sin(plane), -sign * np.cos(plane), np.zeros(len(plane))]
    )
    spin = rotation((e - h) / np.linalg.norm(e - h), sign * roll)
    upper = rotation(axes, lift) @ spin
    # Preserve the opening of the elbow in its own transported hinge plane.
    hinge = np.cross(e - h, w - e)
    if np.linalg.norm(hinge) < 1e-8:
        raise ValueError("Arm needs a bent neutral elbow")
    lower = upper @ rotation(hinge / np.linalg.norm(hinge), bend)
    z = [0, 0, 1]
    y = [0, 1, 0]
    x = [1, 0, 0]
    elevated = smooth(0.16, 2.95, lift)
    projected = np.sin(lift) * np.sin(plane)
    across = np.sin(lift) * np.maximum(0, -np.cos(plane))
    yaw = advance + 0.30 * projected + 0.22 * across - 0.07 * elevated
    rise = slope + 0.32 * elevated + 0.035 * projected
    upward = 0.82 * elevated + 0.055 * projected
    # Restrict local search to the region where there is an actual reach.
    window = smooth(0, 0.65, lift)
    radius = abs(h[0] - c[0])
    rib = np.array([0.0, c[1], center[2] - 0.25 * radius])
    radii = np.array([radius, abs(center[1] - rib[1]) + 0.12 * radius, 1.08 * radius])

    def candidate(az, el):
        clav = rotation(z, -sign * az) @ rotation(y, -sign * el)
        joint = c + _apply(clav, h - c)
        blade_rot = (
            rotation(z, -sign * az)
            @ rotation(y, -sign * (upward[:, None] + el - rise[:, None]))
            @ rotation(x, -0.16 * elevated[:, None])
        )
        desired = joint + _apply(blade_rot, center - h) - center
        slide = glide(center, rib, radii, desired)
        blade_pos = center + slide
        arm_R = np.broadcast_to(upper[:, None], clav.shape)
        mat = np.stack(
            [
                np.broadcast_to(np.eye(4)[:3], clav.shape[:-1] + (4,)),
                _affine(clav, c, c),
                _affine(blade_rot, center, blade_pos),
                _affine(arm_R, h, joint),
            ],
            axis=2,
        )
        return clav, blade_rot, slide, joint, effort(tendons, mat)

    offsets = np.radians(np.array([(a, b) for a in (-8, 0, 8) for b in (-5, 0, 5)]))
    scan = offsets[None] * window[:, None, None]
    score = candidate(yaw[:, None] + scan[:, :, 0], rise[:, None] + scan[:, :, 1])[-1]
    cost = feedback * (score - score.min(1, keepdims=True)) + 0.25 * (offsets**2).sum(1)
    probability = np.exp(-cost / 0.005)
    correction = np.einsum(
        "tk,tkj->tj", probability / probability.sum(1, keepdims=True), scan
    )
    clav, blade_rot, slide, joint, loss = candidate(
        (yaw + correction[:, 0])[:, None], (rise + correction[:, 1])[:, None]
    )
    return dict(
        clavicle=clav[:, 0],
        blade=blade_rot[:, 0],
        slide=slide[:, 0],
        joint=joint[:, 0],
        upper=upper,
        lower=lower,
        correction=correction,
        baseline=score[:, 4],
        cost=loss[:, 0],
    )


def track(frames, stations):
    """Shape-preserving interpolation of authored angle keys, degrees in, radians out."""
    return np.radians(section_values(np.asarray(frames, float), stations))


def bind(obj, rig, atlas):
    """Add editable deform bones and distribute posterior support on a fresh neutral Rigify carrier."""
    import bpy
    from .body_sections import transfer_frames
    from .tissue_rig import BINDINGS

    keys = obj.data.shape_keys.key_blocks
    edges = np.array([e.vertices[:] for e in obj.data.edges])
    if not np.array_equal(edges, atlas["edges"]) or not np.allclose(
        rig.matrix_world, obj.matrix_world
    ):
        raise ValueError("Registration changed or unmatched rig space")
    if any("DEF-scapula." + s in rig.data.bones for s in "LR"):
        raise ValueError("Already bound")
    bind = np.array([v.co[:] for v in keys[0].data])
    axis = transfer_frames(atlas["neutral"], bind, edges)
    shape = np.einsum("vij,vj->vi", axis, atlas["shape"])
    key = obj.shape_key_add(name="Regional muscle profile", from_mix=False)
    key.data.foreach_set("co", np.ascontiguousarray(bind + shape, "f").ravel())
    key.value = 1.0
    root = rig.pose.bones["DEF-spine"]
    offset = np.array(root.bone.head_local) - np.array(root.head)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        for s in "LR":
            bone = rig.data.edit_bones.new("DEF-scapula." + s)
            bone.head, bone.tail = atlas[s + "_blade"] + offset
            bone.use_deform = True
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    bindings = BINDINGS.copy()
    for s in "LR":
        bindings["scapula." + s] = "scapula." + s
        scap = obj.vertex_groups.new(name="DEF-scapula." + s)
        groups = {
            g.index: g
            for g in obj.vertex_groups
            if g.name.startswith(("DEF-spine", "DEF-shoulder." + s))
        }
        for i in np.flatnonzero(atlas[s + "_weight"] > 0.001):
            share = float(atlas[s + "_weight"][i]) * 0.34
            donor = [
                (groups[g.group], g.weight)
                for g in obj.data.vertices[i].groups
                if g.group in groups
            ]
            if donor:
                for group, w in donor:
                    group.add([int(i)], w * (1 - share), "REPLACE")
                scap.add([int(i)], sum(w for _, w in donor) * share, "REPLACE")
    bpy.context.view_layer.update()
    return bindings


def bake(
    rig,
    atlas,
    frames,
    arms,
    chest,
    *,
    pitch=0.0,
    advance=0.0,
    slope=0.0,
    feedback=1.0,
    pelvis=None,
    stride=None,
):
    """Author a new FK take. Optional pelvis keys (frame,x,y,z) translate hips in metres over planted feet; action is not overwritten.
    Arms map L/R to frame, elevation, plane, bend, twist. Chest keys are frame, pitch, yaw.
    All input control angles are in degrees.
    """
    import bpy
    from .rigify_fit import world_fk
    from .blender_motion import _linear, _frames

    frames = _frames(frames)
    scene = bpy.context.scene
    pb = rig.pose.bones
    moves = {}
    chains = {}
    for s in "LR":
        rest = np.array(
            [
                pb[k + "." + s].bone.head_local[:]
                for k in ("shoulder", "upper_arm_fk", "forearm_fk", "hand_fk")
            ]
        )
        chains[s] = rest
        bone = pb["DEF-scapula." + s].bone
        moves[s] = solve(
            rest,
            np.array([bone.head_local[:], bone.tail_local[:]]),
            atlas[s + "_tendons"],
            track(frames, arms[s]),
            advance=np.radians(advance),
            slope=np.radians(slope),
            feedback=feedback,
        )
    lean, yaw = track(frames, chest).T
    rotations = rotation([0, 0, 1], yaw) @ rotation([1, 0, 0], lean + np.radians(pitch))
    head = rotation([0, 0, 1], yaw * 0.62) @ rotation(
        [1, 0, 0], lean * 0.26 + np.radians(pitch) * 0.42
    )
    if stride is not None:
        from .stride import apply

        if pelvis is not None or len(stride["root"]) != len(frames):
            raise ValueError("Use one root trajectory matching the frame range")
        rotations = stride["rotation"] @ rotations
        head = stride["rotation"] @ head
    if pelvis is not None:
        from .stance import planted_pair, apply_stance

        legs = [
            [pb[k + "_fk." + s].bone.head_local[:] for k in ("thigh", "shin", "foot")]
            for s in "LR"
        ]
        shifts, stance = planted_pair(
            legs, section_values(np.asarray(frames, float), pelvis)
        )
    prev = {}
    rig.animation_data_create()
    if rig.animation_data.action is not None:
        rig.animation_data.action.use_fake_user = True
    rig.animation_data.action = bpy.data.actions.new("Shoulder motion")
    scene.frame_start = frames[0]
    scene.frame_end = frames[-1]
    record = []
    for i, f in enumerate(frames):
        scene.frame_set(f)
        if stride is not None:
            apply(rig, stride, i, f, prev)
        if pelvis is not None:
            apply_stance(rig, f, prev, legs, shifts, stance, i)
        world_fk(rig, {"chest": rotations[i]}, f, prev)
        spine = pb["ORG-spine.003"]
        trunk = np.array(spine.matrix @ spine.bone.matrix_local.inverted())
        C = trunk[:3, :3]
        d = {"head": head[i]}
        translations = {}
        for s, m in moves.items():
            d["shoulder." + s] = C @ m["clavicle"][i]
            k = "DEF-scapula." + s
            d[k] = C @ m["blade"][i]
            pivot = np.array(pb[k].bone.head_local)
            translations[k] = C @ (pivot + m["slide"][i]) + trunk[:3, 3] - pivot
        world_fk(rig, d, f, prev, translations)
        for k, control in [
            ("upper_arm_fk", "upper"),
            ("forearm_fk", "lower"),
            ("hand_fk", "lower"),
        ]:
            world_fk(
                rig, {k + "." + s: C @ m[control][i] for s, m in moves.items()}, f, prev
            )
        row = {}
        for s, m in moves.items():
            elbow = np.array(pb["DEF-forearm." + s].head)
            wrist = np.array(pb["DEF-hand." + s].head)
            shoulder = np.array(pb["DEF-upper_arm." + s].head)
            ref = chains[s]
            row[s] = dict(
                shoulder=shoulder.tolist(),
                elbow=elbow.tolist(),
                wrist=wrist.tolist(),
                center_error=float(
                    np.linalg.norm(shoulder - C @ m["joint"][i] - trunk[:3, 3])
                ),
                length_error=float(
                    np.max(
                        abs(
                            np.linalg.norm(
                                np.diff([shoulder, elbow, wrist], axis=0), axis=1
                            )
                            - np.linalg.norm(np.diff(ref[1:], axis=0), axis=1)
                        )
                    )
                ),
                glide=float(np.linalg.norm(m["slide"][i])),
                correction=np.degrees(m["correction"][i]).tolist(),
                before=float(m["baseline"][i]),
                after=float(m["cost"][i]),
            )
        record.append(row)
    _linear(rig.animation_data.action)
    scene.frame_set(frames[0])
    return record
