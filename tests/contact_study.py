"""Blender: load a settled scene and save a separate contact-corrected copy."""

import bpy as b
import numpy as np
import sys
import json
from pathlib import Path
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.tailoring import fit_layer, collision_surface, crossing_faces

out = Path(sys.argv[-1]).resolve()
out.mkdir()
o = b.data.objects
outer = o["Silk mantle"]
src = o["Shoulder drape"]
inner = o["Sewn robe"]
s = b.context.scene
obs = [x for x in s.objects if x.type == "MESH" and not x.hide_render and x != outer]
fixed = fit_layer(outer, src, obs, gap=0.016, reach=0.36, passes=16)
fixed.name = "Contact fitted mantle"
outer.hide_set(True)
outer.hide_render = True
b.context.view_layer.update()
tree = collision_surface(obs)
ev = fixed.evaluated_get(b.context.evaluated_depsgraph_get())
dist = np.array(
    [tree.find_nearest(ev.matrix_world @ v.co)[3] for v in ev.data.vertices]
)
surface = collision_surface([fixed])
report = dict(
    before=len(crossing_faces(outer, inner)),
    after=len(crossing_faces(fixed, inner)),
    self_pairs=len(surface.overlap(surface)),
    all_contacts=len(surface.overlap(tree)),
    nearest_vertex=float(dist.min()),
    vertices=len(dist),
)
print(report, flush=True)
(out / "check.json").write_text(json.dumps(report, indent=2))
s.camera.data.type = "ORTHO"
for name, angle, width, z in [
    ("Detail", 0.13, 1.75, 1.27),
    ("Full", -0.22, 4.85, 0.72),
    ("Back", 2.85, 2.3, 1.18),
    ("Left", -1.14, 2.38, 1.2),
]:
    cam = s.camera
    cam.location = (
        14 * np.sin(angle),
        -14 * np.cos(angle),
        z + (0.84 if name != "Back" else 3),
    )
    cam.rotation_euler = (
        (Vector((0, 0, z)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    )
    cam.data.ortho_scale = width
    s.render.filepath = "//" + name + ".png"
    if name == "Detail":
        b.ops.wm.save_as_mainfile(filepath=str(out / "Fitted.blend"), compress=True)
    b.ops.render.render(write_still=True)
