"""Pin an active, keyed Blender rig at one frame before detaching its actions."""

import bpy
import numpy as np


def freeze(scene, frame, objects):
    objects = list(objects)
    if scene != bpy.context.scene:
        raise ValueError("Snapshot requires the active scene")
    scene.frame_set(frame)
    bpy.context.view_layer.update()
    poses = [
        (bone, bone.matrix_basis.copy(), bone.matrix.copy())
        for o in objects
        if o.type == "ARMATURE"
        for bone in o.pose.bones
    ]
    transforms = [(o, o.matrix_basis.copy()) for o in objects]
    shapes = [
        (o.data.shape_keys, [(k, k.value) for k in o.data.shape_keys.key_blocks])
        for o in objects
        if o.type == "MESH" and o.data.shape_keys
    ]
    for o, m in transforms:
        o.animation_data_clear()
        o.matrix_basis = m
    for keys, values in shapes:
        keys.animation_data_clear()
        for k, v in values:
            if k != keys.reference_key:
                k.value = v
    for bone, m, _ in poses:
        bone.matrix_basis = m
    bpy.context.view_layer.update()
    for bone, _, expected in poses:
        np.testing.assert_allclose(bone.matrix, expected, atol=2e-5)


def audit(path, rig, frames, names, record=False):
    scene = bpy.context.scene
    current = scene.frame_current
    samples = []
    try:
        for i in frames:
            scene.frame_set(i)
            samples.append([np.array(rig.pose.bones[k].matrix) for k in names])
    finally:
        scene.frame_set(current)
    if record:
        np.save(path, samples)
    else:
        np.testing.assert_allclose(samples, np.load(path), atol=2e-5)
