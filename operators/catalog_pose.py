"""Weight-bearing catalog stance on the native MakeHuman FK skeleton.
The arm spread, opening of the palm and foot angles are independent of limb lengths.
"""

from math import radians, cos, sin
from .pose_fit import pose_delta


def relaxed(
    rig,
    *,
    arm_drop=20.0,
    reach=12.0,
    spread=24.0,
    palm_open=40.0,
    curl=18.0,
    toe_out=16.0,
    roll=0.0,
    yaw=0.0,
    chin=0.0,
    frame=None,
):
    from mathutils import Quaternion, Vector, Matrix
    import bpy

    bones = rig.data.bones

    def turn(axis, deg):
        return Quaternion(axis, radians(deg))

    def apply(n, r):
        pose_delta(rig, n, r, frame)

    def basis(fwd, edge):
        fwd = fwd.normalized()
        n = fwd.cross(edge).normalized()
        return Matrix((fwd, n.cross(fwd), n)).transposed()

    for side, s in ((".L", 1), (".R", -1)):

        def head(n):
            return bones[n + side].head_local

        upper = turn((0, 1, 0), s * arm_drop)
        apply("upperarm01" + side, upper)
        flex = radians(spread)
        flex_y = radians(reach)
        aim = Vector(
            (s * sin(flex) * cos(flex_y), -sin(flex_y), -cos(flex) * cos(flex_y))
        )
        axis = head("wrist") - head("lowerarm01")
        delta = axis.rotation_difference(upper.inverted() @ aim)
        fore = upper @ delta
        # Radial and ulnar metacarpals define the roll rather than the wrist bone's y-axis.
        finger = head("finger3-1") - head("wrist")
        width = head("finger2-1") - head("finger5-1")
        palm = basis(finger, width)
        a = radians(palm_open)
        palm_direction = aim.lerp(Vector((0.0, -0.20, -1)), 0.32)
        goal = basis(palm_direction, Vector((s * sin(a), -cos(a), 0)))
        hand = (goal @ palm.transposed()).to_quaternion()
        # Split the axial component across both forearm bones. Keep the input
        # finger orientation identical, and do not collapse the wrist into the cuff.
        local = fore.inverted() @ hand
        shaft = axis.normalized()
        twist = Quaternion((local.w, *local.axis.project(shaft) * sin(local.angle / 2)))
        if twist.magnitude < 1e-6:
            twist = Quaternion()
        twist.normalize()
        first = Quaternion().slerp(twist, 0.25)
        second = Quaternion().slerp(twist, 0.6)
        apply("lowerarm01" + side, delta @ first)
        apply("lowerarm02" + side, second)
        apply("wrist" + side, (first @ second).inverted() @ local)
        across = palm.col[1]
        for digit in range(2, 6):
            for joint, share in enumerate((0.43, 0.74, 0.35), 1):
                apply(
                    "finger%d-%d%s" % (digit, joint, side),
                    turn(across, -s * curl * share * (0.72 + 0.15 * (digit - 2))),
                )
        # Counterturn the ankle so contact remains parallel to the floor.
        apply("upperleg01" + side, turn((0, 0, 1), s * toe_out * 0.36))
        apply("foot" + side, turn((0, 0, 1), s * toe_out * 0.64))
    delta = turn((0, 0, 1), yaw) @ turn((0, 1, 0), roll) @ turn((1, 0, 0), -chin)
    for n, w in (("neck01", 0.22), ("neck02", 0.22), ("neck03", 0.20), ("head", 0.36)):
        apply(n, Quaternion().slerp(delta, w))
    bpy.context.view_layer.update()


def wrist_volume(body, rig, *, fraction=0.75):
    """Restore wrist girth from the metacarpal span without moving joint pivots.

    Solve elliptical section size on the fitted skin. Blend to zero before the
    knuckles and before the forearm belly. Output stays on a removable shape key.
    """
    import bpy
    import numpy as np

    if body.data.shape_keys is None:
        body.shape_key_add(name="Basis", from_mix=False)
    raw = np.asarray([v.co[:] for v in body.data.vertices])
    fit = body.shape_key_add(name="Carpal volume", from_mix=True)
    p = np.asarray([v.co[:] for v in fit.data])
    offset = np.zeros_like(raw)
    for side in (".L", ".R"):

        def joint(n):
            return np.asarray(rig.data.bones[n + side].head_local)

        pivot = joint("wrist")
        radius = joint("finger2-1") - joint("finger5-1")
        width = np.linalg.norm(radius)
        axis = pivot - joint("lowerarm02")
        axis /= np.linalg.norm(axis)
        d = p - pivot
        length = d @ axis
        radial = d - length[:, None] * axis
        distance = np.linalg.norm(radial, axis=1)
        ring = (np.abs(length) < 0.26 * width) & (distance < width * 0.68)
        if ring.sum() < 5:
            continue

        target = fraction * width
        scale = np.clip(target / (2 * np.median(distance[ring])), 1, 1.48)
        x = np.clip(
            1 - np.abs(length) / np.where(length > 0, width * 0.89, width * 1.35), 0, 1
        )
        weight = x * x * (3 - 2 * x) * (distance < width * 0.86)
        offset += radial * weight[:, None] * (scale - 1)
    fit.data.foreach_set("co", np.ascontiguousarray(raw + offset, dtype="f").ravel())
    fit.value = 1
    body.data.update()
    bpy.context.view_layer.update()
    return fit


def refit_hand_bind(body, rig):
    """Cancel common hand translation left by relative body morphs.

    Measure in the unposed mesh's local space, before the armature modifier.
    A single translation per side preserves the residual shape of the palm,
    wrist and fingers. The offset fades along the forearm in bind space.
    Repeating this operation refreshes one additive key without rebaking the
    existing morphs or changing the armature. Run after setting body shape.
    """
    import bpy
    import numpy as np

    name = "Hand bind registration"
    keys = body.data.shape_keys
    report = {"key": None, "sides": {}}
    if keys is None:
        return report
    if not keys.use_relative:
        raise ValueError("Hand registration requires relative shape keys")
    bpy.context.view_layer.update()
    vertices = body.data.vertices
    existing = keys.key_blocks.get(name)

    def coords(key):
        a = np.empty((len(vertices), 3), dtype="f")
        key.data.foreach_get("co", a.ravel())
        return a.astype(float)

    base = coords(keys.reference_key)
    shift = np.zeros_like(base)
    for key in keys.key_blocks:
        if key in (keys.reference_key, existing) or key.mute or not key.value:
            continue
        delta = coords(key) - coords(key.relative_key)
        if key.vertex_group and key.vertex_group in body.vertex_groups:
            vg = body.vertex_groups[key.vertex_group].index
            delta *= np.array(
                [sum(g.weight for g in v.groups if g.group == vg) for v in vertices]
            )[:, None]
        shift += delta * key.value

    world = np.asarray(body.matrix_world.to_3x3())
    back = body.matrix_world.inverted() @ rig.matrix_world
    correction = np.zeros_like(base)
    for side in (".L", ".R"):
        # Use distal digit cores as independent votes. This excludes wrist
        # volume, muscles and surface details at the heel of the hand.
        def groups(*prefixes):
            return {
                g.index
                for g in body.vertex_groups
                if g.name.endswith(side) and g.name.startswith(prefixes)
            }

        hand = groups("wrist", "metacarpal", "finger")
        forearm = groups("lowerarm")
        anchors = {
            g.index: []
            for g in body.vertex_groups
            if g.name.startswith("finger") and g.name.endswith("-3" + side)
        }
        if not hand or not forearm or len(anchors) < 3:
            raise ValueError(f"Expected MakeHuman hand and forearm groups {side}")
        influence = np.zeros((len(vertices), 2))
        for v in vertices:
            for g in v.groups:
                if g.group in hand:
                    influence[v.index, 0] += g.weight
                    if g.group in anchors and g.weight > 0.55:
                        anchors[g.group].append(v.index)
                elif g.group in forearm:
                    influence[v.index, 1] += g.weight
        votes = [np.median(shift[ix], axis=0) for ix in anchors.values() if ix]
        if len(votes) < 3:
            raise ValueError(f"Too few independent digit anchors {side}")
        common = np.median(votes, axis=0)
        if not np.isfinite(common).all():
            raise ValueError("Non-finite shape key offsets")
        elbow, wrist = [
            np.array(back @ rig.data.bones[k + side].head_local)
            for k in ("lowerarm01", "wrist")
        ]
        axis = wrist - elbow
        if axis @ axis < 1e-12:
            raise ValueError(f"Degenerate forearm {side}")
        t = ((base - elbow) @ axis) / (axis @ axis)
        # Start the plateau before the most proximal wrist vertex. The
        # derivative vanishes at both ends, including the transition to skin
        # that is still weighted partly to the elbow.
        core = influence[:, 0] > 0.5
        end = np.clip(t[core].min(), 0.55, 0.87)
        u = np.clip((t - 0.14) / (end - 0.14), 0, 1)
        weight = np.maximum(influence[:, 0], u * u * (3 - 2 * u) * influence.sum(1))
        weight = np.clip(weight, 0.0, 1.0)
        weight[core] = 1.0
        correction -= weight[:, None] * common
        mm = (world @ common) * 1000.0
        report["sides"][side[1]] = {
            "offset_mm": mm.tolist(),
            "magnitude_mm": float(np.linalg.norm(mm)),
            "hand_vertices": int(core.sum()),
            "taper_vertices": int(np.count_nonzero((weight > 0) & (weight < 0.999))),
            "anchor_deviation_mm": float(
                np.max(np.linalg.norm((votes - common) @ world.T, axis=1)) * 1000
            ),
        }
    if existing is None and not np.any(np.abs(correction) > 1e-8):
        return report
    key = existing or body.shape_key_add(name=name, from_mix=False)
    key.relative_key = keys.reference_key
    key.data.foreach_set(
        "co", np.ascontiguousarray(base + correction, dtype="f").ravel()
    )
    key.value = 1.0
    key.mute = False
    report["key"] = key.name
    body.data.update()
    bpy.context.view_layer.update()
    return report
