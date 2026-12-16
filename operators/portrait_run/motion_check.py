"""Blender regression clip for the native portrait rig. Use a fresh output folder."""

import json
import subprocess
import sys
import tempfile
from math import radians
from pathlib import Path

import bpy as b
import numpy as np
from mathutils import Vector

dest = Path(sys.argv[-1]).resolve()
dest.mkdir(parents=True, exist_ok=False)
s = b.context.scene
head = s.objects["Portrait"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_rig import check_rest

rest_mesh = np.load(Path(b.data.filepath).parent / "mesh.npz")["vertices"]
check_rest(head, rest_mesh[:, [0, 2, 1]] * [0.01, -0.01, 0.01])
rig = s.objects["Portrait rig"]
keys = head.data.shape_keys.key_blocks
bones = rig.pose.bones
s.frame_start = 1
s.frame_end = 72
s.render.fps = 24


def rotations(name, values):
    for frame, xyz in values:
        bone = bones[name]
        bone.rotation_euler = [radians(x) for x in xyz]
        bone.keyframe_insert(data_path="rotation_euler", frame=frame)


def shape(name, values):
    for frame, value in values:
        keys[name].value = value
        keys[name].keyframe_insert(data_path="value", frame=frame)


rotations(
    "Neck",
    [
        (1, (0, 0, 0)),
        (6, (-1, 0, -1)),
        (18, (-4, -3, -32)),
        (23, (-4, -3, -34)),
        (31, (8, -1, -30)),
        (39, (-2, 2, -20)),
        (53, (-3, 4, 21)),
        (59, (-2, 3, 23)),
        (72, (0, 0, 0)),
    ],
)
for name in ["Eye.L", "Eye.R"]:
    rotations(
        name,
        [
            (1, (0, 0, 0)),
            (3, (0, 0, -1)),
            (6, (-2, 0, -13)),
            (19, (0, 0, -2)),
            (26, (2, 0, 0)),
            (31, (-4, 0, 1)),
            (37, (-2, 0, 7)),
            (42, (0, 0, 12)),
            (54, (0, 0, 2)),
            (60, (1, 0, -6)),
            (72, (0, 0, 0)),
        ],
    )
rotations(
    "Jaw",
    [
        (f, (a, 0, 0))
        for f, a in [
            (1, 0),
            (18, 0),
            (24, 10),
            (30, 2),
            (35, 6),
            (40, 0),
            (55, 1),
            (72, 0),
        ]
    ],
)
shape(
    "UpperLip", [(1, 0), (18, 0), (24, 0.45), (30, 0.08), (35, 0.32), (40, 0), (72, 0)]
)
shape("Smile", [(1, 0), (31, 0), (48, 0.54), (56, 0.63), (72, 0)])
for name in ["Blink_L", "Blink_R"]:
    shape(
        name,
        [(1, 0), (9, 0), (11, 1), (12, 1), (15, 0), (39, 0), (41, 1), (44, 0), (72, 0)],
    )
s.frame_set(1)
b.context.view_layer.update()
cam = s.camera
cam.location = (0, -8, 0)
cam.rotation_euler = (
    (Vector((0, 0, 0)) - cam.location).to_track_quat("-Z", "Y").to_euler()
)
cam.data.ortho_scale = 3.27
s.render.resolution_x = s.render.resolution_y = 640
s.render.image_settings.color_depth = "8"
s.cycles.samples = 14
s.render.use_persistent_data = True
s.render.filepath = "//frames/"
prefs = b.context.preferences.addons["cycles"].preferences
if s.cycles.device == "GPU":
    prefs.compute_device_type = json.loads(
        (Path(b.data.filepath).parent / "worker.json").read_text()
    )["device"]
    prefs.get_devices()
    for dev in prefs.devices:
        dev.use = dev.type == prefs.compute_device_type
guides = b.data.collections["Guides"]
guides.hide_viewport = False
b.context.view_layer.update()
rest = {o.name: o.matrix_world.copy() for o in s.objects if o.parent_bone}
errors = []
for f in range(1, 73):
    s.frame_set(f)
    b.context.view_layer.update()
    for name, T in rest.items():
        obj = s.objects[name]
        bone = bones[obj.parent_bone]
        delta = bone.matrix @ bone.bone.matrix_local.inverted()
        errors.append(
            float(np.abs(np.asarray(obj.matrix_world) - np.asarray(delta @ T)).max())
        )
    for name in ["Cilia", "Upper margin", "Waterline"]:
        curves = s.objects[name].data.shape_keys
        for key in ["Blink_L", "Blink_R"]:
            assert abs(curves.key_blocks[key].value - keys[key].value) < 1.0e-4
assert max(errors) < 1.0e-4, max(errors)
guides.hide_viewport = True
s.frame_set(1)
b.ops.wm.save_as_mainfile(filepath=str(dest / "Performance.blend"), compress=True)
(dest / "attachments.json").write_text(
    json.dumps(
        dict(frames=72, objects=list(rest), max_matrix_error=max(errors)), indent=2
    )
)
print("ATTACHMENTS", len(rest), max(errors), flush=True)
with tempfile.TemporaryDirectory(dir=dest) as tmp:
    for f in range(1, 73):
        s.frame_set(f)
        path = Path(tmp) / ("%03d.png" % f)
        s.render.filepath = str(path)
        b.ops.render.render(write_still=True)
        if f in (1, 11, 24, 31, 54, 72):
            (dest / path.name).write_bytes(path.read_bytes())
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-framerate",
            "24",
            "-start_number",
            "1",
            "-i",
            str(Path(tmp) / "%03d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "15",
            "-movflags",
            "+faststart",
            str(dest / "Motion.mp4"),
        ],
        check=True,
    )
