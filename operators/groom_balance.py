"""Rebalance a centre-parted native groom on its live scalp without rebaking back locks."""

import numpy as np
from .animated_socket import ramp
from .groom_finish import read_uniform
from .hair_locks import lock_bundle


def advance(paths, cap, angle, *, front=False):
    """Pitch the frontal shell along its fitted ellipsoid. Preserve the hanging mass."""
    a = np.asarray(paths)
    if a.ndim != 3 or a.shape[-1] != 3 or not 0 <= angle <= 0.21:
        raise ValueError("Expected uniform Z-up paths and a small positive pitch")
    out = a.copy()
    for start in range(0, len(a), 2400):
        dst = out[start : start + 2400]
        q = (dst - cap.center) / cap.radii
        x, y, z = q.transpose(2, 0, 1)
        gate = ramp((z + 0.035) / 0.52) * ramp((0.95 - y) / 0.99)
        free = ramp(np.linalg.norm(dst - dst[:, :1], axis=-1) / (0.39 * cap.unit))
        # The front and vertex turn together. Bend more freely outside the scalp,
        # tapering the correction over the occiput and under the part.
        phi = angle * gate * (0.98 + 0.75 * free) * (0.94 + 0.06 * np.cos(x * 6))
        v = np.cos(phi)
        w = np.sin(phi)
        dst[:, :, 1] = cap.center[1] + cap.radii[1] * (v * y - w * z)
        dst[:, :, 2] = cap.center[2] + cap.radii[2] * (w * y + v * z)
        if front:
            fringe = (
                free
                * ramp((0.63 - z) / 0.46)
                * ramp((z + 1.7) / 1.33)
                * ramp((-y - 0.25) / 0.43)
            )
            dst[:, :, 0] -= angle * 0.72 * cap.unit * fringe * np.tanh(x * 4)
            dst[:, :, 1] -= angle * 1.16 * cap.unit * fringe
        active = gate[:, 0] > 1.0e-5
        if active.any():
            dst[active] = cap.surface.rebind(
                dst[active],
                fade=max(0.092, min(0.6, 5 / dst.shape[1])),
                clearance=-0.003 * cap.unit,
            )[0]
    return out


def _intervals(beats):
    a = np.asarray(beats, float)
    if (
        a.ndim != 2
        or a.shape[1] != 3
        or not np.isfinite(a).all()
        or np.any(a[:, :2] % 1)
        or np.any(a[:, 1] <= a[:, 0])
        or np.any(np.abs(a[:, 2]) > 1.25)
        or np.any(a[1:, 0] <= a[:-1, 1])
    ):
        raise ValueError("Need disjoint frame intervals and strengths in [-1.25,1.25]")
    return a


def travel(guides, sides, beats):
    """Turn successively freer tangents across the brow, maintaining segment lengths.

    A beat is (first frame, last frame, signed strength). Positive crosses
    left to right. Along each lock the impulse propagates with phase delay.
    """
    a = _intervals(beats)
    g = np.asarray(guides, float)
    side = np.array(sides)[:, None]
    if (
        g.ndim != 3
        or g.shape[-1] != 3
        or g.shape[1] < 2
        or len(side) != len(g)
        or not np.isfinite(g).all()
    ):
        raise ValueError("Expected uniform paths with a side for every guide")
    d = np.diff(g, axis=1)
    arc = np.linalg.norm(d, axis=-1).cumsum(1)
    u = arc / np.maximum(arc[:, -1:], 1e-8)
    phase = np.arange(len(g))[:, None] / len(g)
    free = ramp((u - 0.035) / 0.26)
    samples = {}
    for first, last, strength in a:
        lead = side * strength < 0
        for k in range(int(first) - 1, int(last) + 2):
            t = (k - first) / (last - first)
            if t < 0 or t > 1:
                samples.setdefault(k, np.zeros_like(g))
                continue
            wake = np.clip(t + 0.14 * (0.48 - u) + 0.17 * (0.44 - phase), 0, 1)
            arc_angle = (
                0.58
                + 0.52 * np.sin(np.pi * (wake + 0.22))
                + 0.31 * np.sin(3.6 * u + phase * 3.9)
            )
            wave = 0.22 * np.sin((3.1 * u - 4.7 * wake + phase * 2) * 1.21)
            push = free * strength * (1 - 0.9 * ramp((t - 0.72) / 0.28))
            phi = np.where(lead, -(arc_angle + wave), 0.32 + wave) * push
            # Fan away from the brow before a passing lock crosses the cheek.
            tilt = (
                -abs(push)
                * (0.21 + 0.28 * np.cos(4.5 * u - 2.1 * wake))
                * (0.74 + 0.26 * lead)
            )
            x, y, z = d.transpose(2, 0, 1)
            s, c = np.sin(phi), np.cos(phi)
            x, z = c * x + s * z, -s * x + c * z
            s, c = np.sin(tilt), np.cos(tilt)
            y, z = c * y - s * z, s * y + c * z
            delta = np.zeros_like(g)
            delta[:, 1:] = np.cumsum(np.stack((x, y, z), axis=-1) - d, axis=1)
            samples[k] = delta
    frames = sorted(samples)
    return frames, np.stack([samples[f] for f in frames])


def _source_bank(temple):
    return next(
        (
            node.inputs["Object"].default_value
            for mod in temple.modifiers
            if mod.type == "NODES"
            and mod.node_group
            and mod.name.startswith("Guide travel")
            for node in mod.node_group.nodes
            if node.bl_idname == "GeometryNodeObjectInfo"
            and node.inputs["Object"].default_value
        ),
        None,
    )


def _carry(temple, source, guides, frames, offsets):
    """Remap the original animated guide lanes to shorter corner strands."""
    attr = temple.data.attributes.get("aw_guide_first")
    if not attr:
        return frames, offsets
    carrier = _source_bank(temple)
    if not carrier or not carrier.data.shape_keys:
        return frames, offsets
    keys = carrier.data.shape_keys.key_blocks
    origin = np.empty(len(source), "i")
    attr.data.foreach_get("value", origin)
    match = [np.argmin(np.linalg.norm(source[:, -1] - g[-1], axis=-1)) for g in guides]
    ids = origin[match, None] + np.rint(
        np.linspace(0, source.shape[1] - 1, len(guides[0]))
    ).astype(int)
    ratio = np.linalg.norm(np.diff(guides, axis=1), axis=-1).sum(
        axis=1
    ) / np.linalg.norm(np.diff(source[match], axis=1), axis=-1).sum(axis=1)
    rate = np.minimum(1.0, ratio)[:, None, None] * 0.78
    raw = np.empty((len(carrier.data.vertices), 3), "f")
    result = dict(zip(frames, offsets))
    for key in keys:
        if key.name.startswith("Travel "):
            instant = float(key.name.split()[1])
            key.data.foreach_get("co", raw.ravel())
            sway = raw[ids] * rate
            if instant in result:
                result[instant] += sway * 0.46
            else:
                result[instant] = sway
    steps = sorted(result)
    return steps, np.stack([result[k] for k in steps])


def _framing(scene, rig, cap, temple, beats, seed):
    from .groom_mantle import _fringe
    from .portrait_relief import add_strands
    from .costume_bind import attach
    from .guide_inertia import carrier, transfer

    source = read_uniform(temple)[0]
    roots = (source[:, 0] - cap.center) / cap.radii
    entry = np.median(np.arctan2(-roots[:, 1], roots[:, 2]))
    rng = np.random.default_rng(seed)
    paths, radii, guides, sides, slots = [], [], [], [], []
    u = cap.unit
    # Split the shorter side into several interleaved lengths to give the
    # advancing part a soft edge. Long slips follow the existing foreground lock.
    sign = (
        np.sign(np.median(source[np.argmin(source[:, -1, 2]), -5:, 0] - cap.center[0]))
        or 1
    )
    for side in (-sign, sign):
        for i, (length, weight) in enumerate(
            ((1.91, 0.084), (0.98, 0.054), (1.41, 0.029), (2.58, 0.026))
        ):
            if side == sign:
                length *= 1.24
            n = round(322 * (weight / 0.084) ** 1.38)
            curve = _fringe(cap, entry, side, rng, length, i in (1, 3))
            z = ((curve - cap.center) / cap.radii)[:, 2]
            loose = ramp((0.7 - z) / 0.48)
            edge = 0.113 + 0.054 * np.cos(i * 2.1) + 0.057 * np.sin(z * 3.4 + i * 1.7)
            curve[:, 0] -= cap.radii[0] * side * edge * loose
            curve[:, 1] -= u * (0.14 + 0.025 * np.cos(i + z * 4)) * loose
            bundle = lock_bundle(
                curve,
                n,
                u * weight,
                samples=49,
                clusters=max(3, n // 54),
                flyaway=0.065,
                tip_spread=0.12,
                root_radius=0.00135 * u,
                tip_ratio=0.071,
                waves=[(u * 0.84, u * 0.011, u * 0.19), (u * 0.33, u * 0.005, u * 0.1)],
                wave_start=0.035,
                wave_rise=0.24,
                seed=int(rng.integers(2**30)),
            )
            q = cap.surface.rebind(bundle["paths"], fade=0.124, clearance=-u * 0.003)[0]
            slots.extend([len(guides) * q.shape[1]] * len(q))
            paths.append(q)
            radii.append(bundle["radii"])
            guides.append(q.mean(axis=0))
            sides.append(side)
    obj = add_strands(
        "Part slips",
        np.concatenate(paths),
        np.concatenate(radii),
        temple.data.materials[0],
        temple.users_collection[0],
    )
    obj.matrix_world = rig.matrix_world
    attach(obj, rig, temple.parent_bone)
    if len(beats):
        frames, d = travel(guides, sides, beats)
        frames, d = _carry(temple, source, guides, frames, d)
        bank = carrier(
            scene, frames, d.reshape(len(frames), -1, 3), label="Fringe sweep"
        )
        transfer(bank, obj, slots, paths[0].shape[1])
    return len(slots)


def apply(
    scene, *, beats=(), angle=0.108, seed=93, temple="Temple", eyes=("eye.L", "eye.R")
):
    """Edit a centre-parted groom once before screen-density reduction.

    The primary sweep and its guide attributes remain in place. Beats are
    optional intervals on the input clip's clock, before any retiming.
    """
    import bpy
    from .groom_mantle import Scalp

    rig = scene.objects[scene["aw_actor"]]
    skin = scene.objects[scene["aw_skin"]]
    front = scene.objects[temple]
    if front.get("aw_advanced") or front.parent != rig or front.type != "CURVES":
        raise ValueError("Expected original head-bound temple guides")
    layers = [
        ob
        for ob in front.users_collection[0].objects
        if ob.type == "CURVES"
        and ob.parent == rig
        and ob.parent_bone == front.parent_bone
    ]
    original = rig.data.pose_position
    try:
        rig.data.pose_position = "REST"
        bpy.context.view_layer.update()
        cap = Scalp(skin, rig, eyes, to_rig=True)
        if any(
            not np.allclose(
                np.asarray(ob.matrix_world), np.asarray(rig.matrix_world), atol=2.0e-5
            )
            for ob in layers
        ):
            raise ValueError("Need curves in rig rest coordinates")
        if len(beats):
            _intervals(beats)
        info = {}
        for ob in layers:
            p, _ = read_uniform(ob)
            m = advance(p, cap, angle, front=(ob == front))
            ob.data.attributes["position"].data.foreach_set(
                "vector", np.ascontiguousarray(m, dtype="f").ravel()
            )
            ob.data.update_tag()
            group = ((p[:, 0, 1] - cap.center[1]) / cap.radii[1]) < -0.72
            if group.any():
                info[ob.name] = round(
                    float(
                        np.median(p[group, 0, 2] - m[group, 0, 2])
                        * rig.matrix_world.to_scale().z
                        * 1000
                    ),
                    2,
                )
        count = _framing(scene, rig, cap, front, beats, seed)
        front["aw_advanced"] = True
        return {"hairline_drop_mm": info, "slips": count, "beats": len(beats)}
    finally:
        rig.data.pose_position = original
        bpy.context.view_layer.update()


def lead(scene, tracks, *, prefix="A", start=1, fps=30, collection="05 | Groom"):
    """Prepend guide inertia to a shifted take without re-registering any strands."""
    import bpy
    from .partner_capture import inertia_groups
    from .guide_inertia import solve
    from .blender_motion import _linear

    frames = start + np.arange(len(tracks["time"]))
    rig = scene.objects[scene["aw_actor"]]
    bound = [
        ob
        for ob in bpy.data.collections[collection].all_objects
        if ob.type == "CURVES"
        and ob.parent == rig
        and ob.data.attributes.get("aw_guide_first")
    ]
    groups = inertia_groups(rig, tracks, prefix, frames, bound)
    banks, stats = {}, {}
    if not groups:
        raise ValueError("No bound guides")
    for ob, mats, _, opts in groups:
        bank = _source_bank(ob)
        if bank is None or bank.data.shape_keys.key_blocks.get(f"Lead {start:.3f}"):
            raise ValueError("Expected a shifted, unextended guide bank")
        paths, _ = read_uniform(ob)
        ids = np.empty(len(paths), "i")
        ob.data.attributes["aw_guide_first"].data.foreach_get("value", ids)
        base = np.unique(ids)
        guides = np.stack([paths[ids == i].mean(0) for i in base])
        linear = mats[:, :3, :3]
        goals = (
            guides[None] @ linear.transpose(0, 2, 1)[:, None]
            + mats[:, None, None, :3, 3]
        )
        d = solve(goals, fps=fps, **opts)
        local = d.reshape(len(d), -1, 3) @ np.linalg.inv(linear).transpose(0, 2, 1)
        if bank not in banks:
            banks[bank] = np.zeros((len(frames), len(bank.data.vertices), 3), "f")
        slots = (base[:, None] + np.arange(paths.shape[1])).ravel()
        banks[bank][:, slots] = local
        stats[ob.name] = dict(
            peak=float(np.linalg.norm(d, axis=-1).max()),
            root=float(np.linalg.norm(d[:, :, 0], axis=-1).max()),
            lanes=len(base),
        )
    for bank, values in banks.items():
        keys = bank.data.shape_keys
        first = keys.key_blocks[1]
        first.value = 0.0
        first.keyframe_insert("value", frame=float(frames[-1]))
        for k, delta in zip(frames, values):
            key = bank.shape_key_add(name=f"Lead {k:.3f}", from_mix=False)
            key.data.foreach_set("co", np.ascontiguousarray(delta).ravel())
            for t in (k - 1, k, k + 1):
                key.value = float(k == t)
                key.keyframe_insert("value", frame=float(t))
        _linear(keys.animation_data.action)
    scene.frame_set(scene.frame_current)
    return stats


def ground(scene, *, floor=0.0, gap=0.0018, softness=0.029, collection="05 | Groom"):
    """Resolve a Z-up contact plane after guide motion. Preserves screen LOD.

    The contact is a C1 compression of the final centimetres above a fixed
    support. Outside the transition the geometry is passed through exactly.
    """
    import bpy

    if not np.isfinite([floor, gap, softness]).all() or softness <= 0 or gap < 0:
        raise ValueError("Expected a height, non-negative gap and positive transition")
    hair = [
        obj
        for obj in bpy.data.collections[collection].all_objects
        if obj.type == "CURVES"
    ]
    if not hair or any(obj.modifiers.get("Ground contact") for obj in hair):
        raise ValueError("Expected native hair layers without ground correction")
    ref = bpy.data.objects.new("Hair support plane", None)
    ref.empty_display_size = 0.044
    scene.collection.objects.link(ref)
    ref.location.z = float(floor + gap)
    ref.hide_render = True
    ref.hide_set(True)
    tree = bpy.data.node_groups.new("Groom floor", "GeometryNodeTree")
    for io in ("INPUT", "OUTPUT"):
        tree.interface.new_socket(
            name="Geometry", in_out=io, socket_type="NodeSocketGeometry"
        )

    def node(kind, x, y):
        n = tree.nodes.new(kind)
        n.location = (x, y)
        return n

    link = tree.links.new
    ground_transform = node("GeometryNodeObjectInfo", -1200, 420)
    ground_transform.transform_space = "RELATIVE"
    ground_transform.inputs["Object"].default_value = ref
    local = ground_transform.outputs["Transform"]
    inv = node("FunctionNodeInvertMatrix", -977, 390)
    link(local, inv.inputs[0])

    def transform(point, matrix, x):
        tr = node("FunctionNodeTransformPoint", x, 160)
        link(point, tr.inputs[0])
        link(matrix, tr.inputs[1])
        return tr.outputs[0]

    pos = node("GeometryNodeInputPosition", -967, 114)
    point = transform(pos.outputs[0], inv.outputs[0], -762)
    xyz = node("ShaderNodeSeparateXYZ", -555, 160)
    link(point, xyz.inputs[0])
    z = xyz.outputs["Z"]

    def math(op, a, b, x, y=-66):
        n = node("ShaderNodeMath", x, y)
        n.operation = op
        link(a, n.inputs[0])
        if isinstance(b, float):
            n.inputs[1].default_value = b
        else:
            link(b, n.inputs[1])
        return n.outputs[0]

    inside = math("LESS_THAN", z, float(softness), 20, 522)
    h = math("ADD", z, float(softness), -367)
    h = math("MAXIMUM", h, 0.0, -174)
    h = math("MULTIPLY", h, h, 19)
    h = math("DIVIDE", h, float(4 * softness), 212)
    dst = node("ShaderNodeCombineXYZ", 415, 160)
    link(xyz.outputs["X"], dst.inputs[0])
    link(xyz.outputs["Y"], dst.inputs[1])
    link(h, dst.inputs[2])
    moved = transform(dst.outputs[0], local, 622)
    setpos = node("GeometryNodeSetPosition", 836, 436)
    link(node("NodeGroupInput", 406, 654).outputs[0], setpos.inputs["Geometry"])
    link(inside, setpos.inputs["Selection"])
    link(moved, setpos.inputs["Position"])
    link(setpos.outputs[0], node("NodeGroupOutput", 1050, 441).inputs[0])
    for ob in hair:
        ob.modifiers.new("Ground contact", "NODES").node_group = tree
    return len(hair)
