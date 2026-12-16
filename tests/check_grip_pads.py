"""Blender check for a MakeHuman grasp. Include raised trim in the target."""

import bpy
import sys
import json
from pathlib import Path
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.grip_ik import GripProbe

s = bpy.context.scene
rows = {}
for f in (1, 21, 25, 35, 48, 62, 78, 96):
    s.frame_set(f)
    probe = GripProbe(s.objects["Mask grip"].children, Matrix.Identity(4))
    gaps = probe.digit_gaps(s.objects["Body"], ".L")
    rows[f] = {k: round(v * 1000, 3) for k, v in gaps.items()}
print(rows)
Path(bpy.path.abspath("//pads-mm.json")).write_text(json.dumps(rows, indent=2))
for d in (2, 3):
    values = [row[d] for f, row in rows.items() if f >= 25]
    assert max(values) - min(values) < 0.5, "Grip drift"
