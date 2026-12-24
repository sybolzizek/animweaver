"""Measure projected centreline continuity and render optional neutral proof."""

import os
from pathlib import Path
import bpy
import numpy as np
from operators.partner_capture import drive
from mathutils.bvhtree import BVHTree
from bpy_extras.object_utils import world_to_camera_view

root = Path(__file__).resolve().parents[3] / "productions/Jamie"
bpy.ops.wm.open_mainfile(filepath=str(root / "Jamie-Turn.blend"), load_ui=False)
s = bpy.context.scene
q = dict(np.load(os.environ["AW_HOOK"]))
rig = s.objects[s["aw_actor"]]
drive(s, rig, q, "A", np.arange(len(q["time"])) + 1)
for key in bpy.data.objects["Athlete | Body"].data.shape_keys.key_blocks:
    if any(w in key.name.lower() for w in ["muscle", "scale", "vshape"]):
        key.value = 0.0
for f in [1139, 1213, 1191]:
    s.frame_set((f - 735) // 2 + 1)
    g = bpy.context.evaluated_depsgraph_get()
    obj = bpy.data.objects["Rival | Body"].evaluated_get(g)
    p = np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
    tree = BVHTree.FromPolygons(p, [tuple(face.vertices) for face in obj.data.polygons])

    def depth(pos):
        a, b, _, dist = tree.find_nearest(pos)
        return round(float(1000 * dist * np.sign(b.dot(pos - a))), 1)

    rows = []
    projected = []
    for d in range(1, 6):
        coords = [
            rig.matrix_world @ rig.pose.bones[f"finger{d}-{j}.L"].tail
            for j in (1, 2, 3)
        ]
        view = [world_to_camera_view(s, s.camera, xyz) for xyz in coords]
        if d >= 2:
            root_pt = rig.matrix_world @ rig.pose.bones[f"finger{d}-1.L"].head
            lines = np.diff(np.array([root_pt, *coords]), axis=0)
            lines /= np.linalg.norm(lines, axis=1, keepdims=True)
            assert abs(np.linalg.det(lines)) < 0.001
            projected.append(view[-1].x * 1152)
        rows.append([depth(xyz) for xyz in coords])
        if f == 1191:
            print(d, [(round(v.x * 1152), round((1 - v.y) * 648)) for v in view])
    print("Clearance", f, rows)
    if f == 1191:
        assert np.min(np.diff(projected[1:])) > 32
        assert 0 < rows[1][-1] < 15 and 0 < rows[2][-1] < 15
if os.environ.get("AW_HOOK_GRAY"):
    s.render.resolution_x = 720
    s.render.resolution_y = 405
    s.render.resolution_percentage = 100
    s.cycles.samples = 2
    s.cycles.device = "CPU"
    s.cycles.denoiser = "OPENIMAGEDENOISE"
    s.cycles.max_bounces = 1
    s.render.threads_mode = "FIXED"
    s.render.threads = 10
    s.render.filepath = os.environ["AW_HOOK_GRAY"]
    for ob in s.objects:
        if ob.type in ("CURVES", "CURVE") or "Mantle |" in ob.name:
            ob.hide_render = True
    m = bpy.data.materials.new("Test grip")
    m.diffuse_color = (0.37, 0.37, 0.37, 1)
    s.view_layers[0].material_override = m
    s.view_settings.exposure = -1.4
    bpy.ops.render.render(write_still=True)
