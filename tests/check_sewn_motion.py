"""Blender regression for moving pins, physical seams and solver cleanup."""

import sys
from pathlib import Path
import numpy as np
import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.tailoring import Pattern
from operators.sewn_motion import solve

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start = 3
scene.frame_end = 18
scene.frame_set(9)
u, v = np.mgrid[0:1:5j, 0:1:9j]
flat = np.stack([u * 0.1, -v * 0.24], -1)
p = Pattern()
ids = []
for side in range(2):
    start = np.stack([u * 0.1 + 0.107 * side, u * 0, 1 - v * 0.24], -1)
    ids.append(p.panel(str(side), flat, start))
p.sew(ids[0][-1], ids[1][0])
colliders = bpy.data.collections.new("Empty")
scene.collection.children.link(colliders)
frames = np.repeat(p.arrays()[1][None], 16, axis=0)
frames[:, :, 1] += np.linspace(0, 0.045, 16)[:, None]
pins = np.zeros(p.count)
for i in ids:
    pins[i[:, 0]] = 1
out, faces, remap = solve(p, frames, pins, colliders)
assert scene.frame_current == 9 and not len(scene.objects)
assert not len(bpy.data.meshes)
np.testing.assert_array_equal(remap[ids[0][-1]], remap[ids[1][0]])
assert len(faces) == 64
travel = out[-1, remap[ids[0][0, 0]], 1] - out[0, remap[ids[0][0, 0]], 1]
assert abs(travel - 0.045) < 0.0001, travel
assert np.ptp(out[:, remap[ids[1][-1, -1]], 1]) > 0.00001
print("Welded cache", out.shape, "pin travel", travel)
