"""Check rigid grip continuity separately from skin/prop triangle contacts."""

import bpy
import json
from pathlib import Path
import numpy as np
from mathutils.bvhtree import BVHTree

s = bpy.context.scene
rig = s.objects["Skeleton"]
body = s.objects["Body"]
mask = s.objects["Porcelain"]
wrist = rig.pose.bones["wrist.L"]
rows = []
for frame in range(1, 97):
    s.frame_set(frame)
    deps = bpy.context.evaluated_depsgraph_get()
    ob = mask.evaluated_get(deps)
    m = ob.data
    tree = BVHTree.FromPolygons(
        [ob.matrix_world @ v.co for v in m.vertices],
        [tuple(p.vertices) for p in m.polygons],
    )
    mesh = body.evaluated_get(deps).data
    target = BVHTree.FromObject(body, deps)
    if frame == 1:
        labels = []
        for poly in mesh.polygons:
            groups = mesh.vertices[poly.vertices[0]].groups
            labels.append(
                body.vertex_groups[max(groups, key=lambda g: g.weight).group].name
            )
    contacts = {labels[i] for i, j in target.overlap(tree)}
    hand = [k for k in contacts if k.startswith(("finger", "metacarpal", "wrist"))]
    other = sorted(contacts - set(hand))
    pos = ob.matrix_world.inverted() @ wrist.head
    fingers = {
        k.name: tree.find_nearest(k.tail)[3] * 1000
        for k in rig.pose.bones
        if k.name.startswith("finger") and k.name.endswith("-3.L")
    }
    rows.append(
        dict(frame=frame, hand=sorted(hand), other=other, wrist=list(pos), tips=fingers)
    )
print(
    "hand overlaps",
    sum(bool(r["hand"]) for r in rows),
    "other",
    sum(bool(r["other"]) for r in rows),
)
for i in [0, 24, 33, 48, 70, 95]:
    r = rows[i]
    print(i + 1, r["hand"], r["other"], np.round(list(r["tips"].values()), 1))
print("wrist span mm", 1000 * np.ptp([r["wrist"] for r in rows[33:]], axis=0))
print(
    "packed",
    [(x.name, bool(x.packed_file)) for x in bpy.data.images if x.name.endswith(".png")][
        :12
    ],
)
Path(bpy.path.abspath("//grip.json")).write_text(json.dumps(rows, indent=1))
