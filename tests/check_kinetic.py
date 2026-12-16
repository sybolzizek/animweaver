import bpy as b
import numpy as np
from mathutils.bvhtree import BVHTree

s = b.context.scene
rig = s.objects["Skeleton"]
body = s.objects["Body"]
assert len(rig.pose.bones) == 163 and len(body.data.vertices) == 13380
assert all(len(v.groups) for v in body.data.vertices)
parts = [x for x in s.objects if x.name.startswith("Cuff")]
assert len(parts) == 4
values = []
for frame in range(1, 73):
    s.frame_set(frame)
    deps = b.context.evaluated_depsgraph_get()
    tree = BVHTree.FromObject(body, deps)
    row = []
    for ob in parts:
        m = ob.data
        points = [ob.matrix_world @ v.co for v in m.vertices]
        surf = BVHTree.FromPolygons(points, [list(f.vertices) for f in m.polygons])
        hits = tree.overlap(surf)
        gaps = [tree.find_nearest(p)[3] for p in points[len(points) // 2 :: 23]]
        row.append([len(hits), min(gaps), np.median(gaps), max(gaps)])
    values.append(row)
v = np.array(values)
print("contact frames per plate", np.sum(v[:, :, 0] > 0, axis=0))
print("all contact frames", np.sum(v[:, :, 0].sum(1) > 0))
print(
    "gap stats mm",
    np.round(
        np.stack((v[:, :, 1].min(0), np.median(v[:, :, 2], axis=0), v[:, :, 3].max(0)))
        * 1000,
        2,
    ),
)
np.save(b.path.abspath("//clearance.npy"), v)
