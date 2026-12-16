from pathlib import Path
import bpy as b
import numpy as np
from mathutils.bvhtree import BVHTree

s = b.context.scene
rig = s.objects["Skeleton"]
feet = []
hits = []
for frame in range(1, 97):
    s.frame_set(frame)
    feet.append([list(rig.pose.bones["foot" + side].head) for side in [".L", ".R"]])
    if frame not in [1, 12, 21, 31, 42, 49, 60, 69, 82, 96]:
        continue
    deps = b.context.evaluated_depsgraph_get()

    def tree(name):
        return BVHTree.FromObject(s.objects[name], deps)

    body = tree("Body")
    skirt = tree("Skirt")
    row = [len(skirt.overlap(body)), len(skirt.overlap(tree("Sash tail")))]
    for j, side in [(1, ".L"), (-1, ".R")]:
        sleeve = tree("Sleeve" + str(j))
        row.append(len(sleeve.overlap(body)))
        count = 0
        for o in s.objects:
            if o.name.startswith("Scale" + side):
                cap = BVHTree.FromPolygons(
                    [o.matrix_world @ v.co for v in o.data.vertices],
                    [tuple(f.vertices) for f in o.data.polygons],
                )
                count += int(bool(cap.overlap(sleeve)))
        row.append(count)
    hits.append(row)
    print(frame, row, flush=True)
p = np.array(feet)
print(
    "ankle drift mm",
    np.ptp(p[:, 1], axis=0) * 1000,
    np.ptp(p[30:, 0], axis=0) * 1000,
    "step",
    p[-1, 0] - p[0, 0],
    "lift",
    np.ptp(p[:, 0, 2]),
)
print("intersection frames", np.sum(np.array(hits) > 0, axis=0))
