"""Blender side of test_gesture_bake_matches_actual_camera."""

import json
from pathlib import Path
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.ensemble_orbit import key_window
from operators.partner_capture import drive
from operators.shot_clock import set_source_time


def check(folder):
    rest, rows, expected = json.loads((folder / "data.json").read_text())
    with np.load(folder / "poses.npz") as data:
        tracks = dict(data)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    arm = bpy.data.armatures.new("Rig")
    actor = bpy.data.objects.new("Actor", arm)
    scene.collection.objects.link(actor)
    bpy.context.view_layer.objects.active = actor
    bpy.ops.object.mode_set(mode="EDIT")
    for name, (parent, head, tail) in rest["bones"].items():
        bone = arm.edit_bones.new(name)
        bone.head, bone.tail = head, tail
        if parent:
            bone.parent = arm.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    drive(scene, actor, tracks, "A", iter(tracks["time"]))
    action = actor.animation_data.action
    with np.testing.assert_raises(ValueError):
        drive(scene, actor, tracks, "A", (0, 0.005))
    assert actor.animation_data.action == action
    cam = bpy.data.objects.new("View", bpy.data.cameras.new("View"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.rotation_mode = "QUATERNION"
    cam.data.sensor_fit = "VERTICAL"
    cam.data.sensor_height = 24
    key_window(cam, iter(rows))
    errors = []
    for time, side, tip, uv in expected:
        set_source_time(scene, time)
        v = actor.matrix_world @ actor.pose.bones["finger3-3" + side].tail
        p = world_to_camera_view(scene, cam, v)
        mm = np.linalg.norm(np.array(v) - tip) * 1000
        px = np.linalg.norm((np.array([p.x, 1 - p.y]) - uv) * [1920, 1080])
        errors.append((mm, px))
    peak = np.max(errors, axis=0)
    print("Baked fingertip samples, max mm and px", len(errors), peak)
    assert peak[0] < 0.01 and peak[1] < 0.02


if __name__ == "__main__":
    check(Path(sys.argv[sys.argv.index("--") + 1]))
