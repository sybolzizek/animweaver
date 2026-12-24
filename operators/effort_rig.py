"""Rigify capture for articulated mechanics. Shared metre space, Z-up."""

import numpy as np
from .tissue_rig import BINDINGS, LEG_BINDINGS, sample

EXTRA = {k + "." + s: k + "." + s for s in "LR" for k in ("hand", "toe", "scapula")}
BONES = {**BINDINGS, **LEG_BINDINGS, **EXTRA, "spine03": "spine.004"}


def capture(obj, rig, path):
    import bpy
    from .blender_motion import _restore_frame

    scene = bpy.context.scene
    frames = range(scene.frame_start, scene.frame_end + 1)
    pb = rig.pose.bones
    bones = [pb["DEF-" + k] for k in BONES.values()]
    joints = []
    with _restore_frame(scene):
        for f in frames:
            scene.frame_set(f)
            joints.append([[bone.head[:], bone.tail[:]] for bone in bones])
    sample(obj, rig, path, bindings=BONES)
    with np.load(path) as a:
        data = dict(a)
    rest = np.array(
        [
            [
                pb[k + "_fk." + s].bone.head_local[:]
                for k in ("thigh", "shin", "foot", "toe")
            ]
            for s in "LR"
        ]
    )
    np.savez(path, **data, joints=joints, rest=rest)


def apply_plan(rig, plan, rest):
    """Resample FK channels then solve planted legs, keeping original action available."""
    import bpy
    from .stride import apply, _controls
    from .blender_motion import _linear

    scene = bpy.context.scene
    source = rig.animation_data.action
    source.use_fake_user = True
    action = source.copy()
    rig.animation_data.action = action
    times = plan["time"] + scene.frame_start
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in bag.fcurves:
                    values = np.array([curve.evaluate(float(t)) for t in times])
                    keys = curve.keyframe_points
                    keys.clear()
                    keys.add(len(times))
                    keys.foreach_set(
                        "co",
                        np.c_[np.arange(1, len(times) + 1), values].astype("f").ravel(),
                    )
                    curve.update()
    scene.frame_start = 1
    scene.frame_end = len(times)
    rel = (rest[:, 0] - plan["hip"]) @ plan["rotation"].transpose(0, 2, 1)
    controls = _controls(rest[:, :3], plan["root"], rel, plan["feet"], plan["turn"])
    take = dict(plan)
    take["controls"] = {
        s: (*controls[s][:2], plan["footR"][:, j], plan["toeR"][:, j])
        for j, s in enumerate("LR")
    }
    prev = {}
    for i in range(len(times)):
        scene.frame_set(i + 1)
        apply(rig, take, i, i + 1, prev)
    _linear(action)
    scene.frame_set(1)
