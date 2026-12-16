"""Sample evaluated cloth travel, edge stretch and overlap in world space."""

import bpy as b
import numpy as np
from mathutils.bvhtree import BVHTree
from pathlib import Path
import json

s = b.context.scene
names = ["Skirt", "Sleeve1", "Sleeve-1", "Sash tail"]
rest = {}
stats = []
for frame in range(1, 97):
    s.frame_set(frame)
    dg = b.context.evaluated_depsgraph_get()
    body = BVHTree.FromObject(s.objects["Body"], dg)
    row = {"frame": frame}
    for name in names:
        o = s.objects[name]
        obj = o.evaluated_get(dg)
        me = obj.data
        p = np.empty(len(me.vertices) * 3, "f")
        me.vertices.foreach_get("co", p)
        p = p.reshape(-1, 3)
        if frame == 1:
            ids = np.empty(len(me.edges) * 2, "i")
            me.edges.foreach_get("vertices", ids)
            i, j = ids.reshape(-1, 2).T
            rest[name] = [i, j, np.linalg.norm(p[i] - p[j], axis=1), p]
        i, j, length, prev = rest[name]
        strain = np.linalg.norm(p[i] - p[j], axis=1) / np.maximum(1e-8, length)
        travel = np.linalg.norm(p - prev, axis=1) * 24
        rest[name][3] = p
        tree = BVHTree.FromObject(o, dg)
        if name == "Skirt":
            skirt = tree
        row[name] = dict(
            speed95=float(np.percentile(travel, 95)),
            stretch95=float(np.percentile(strain, 95)),
            body=len(tree.overlap(body)),
            hem=float(p[:, 2].min()),
        )
        if name == "Sash tail":
            row[name]["skirt"] = len(tree.overlap(skirt))
    stats.append(row)
Path(b.path.abspath("//motion-report.json")).write_text(json.dumps(stats, indent=1))
for n in names:
    print(
        n,
        "body overlaps",
        sum(x[n]["body"] > 0 for x in stats),
        "peak p95 speed",
        max(x[n]["speed95"] for x in stats),
        "peak p95 stretch",
        max(x[n]["stretch95"] for x in stats),
        "lowest",
        min(x[n]["hem"] for x in stats),
    )
print("Sash-skirt", sum(x["Sash tail"]["skirt"] > 0 for x in stats))
