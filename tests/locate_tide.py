import bpy as b
from mathutils.bvhtree import BVHTree
import numpy as np
from collections import Counter
import json

s = b.context.scene
stats = json.load(open(b.path.abspath("//motion-report.json")))
for name in ("Sleeve1", "Sleeve-1", "Sash tail"):
    print(
        name, "stretch frame", max(stats, key=lambda x: x[name]["stretch95"])["frame"]
    )
counters = [Counter(), Counter()]
for frame in range(1, 97):
    s.frame_set(frame)
    dg = b.context.evaluated_depsgraph_get()
    obj = s.objects["Body"].evaluated_get(dg)
    me = obj.data
    tree = BVHTree.FromObject(obj, dg)
    for k, n in enumerate(["Sleeve1.001", "Sleeve-1.001"]):
        other = BVHTree.FromObject(s.objects[n], dg)
        hits = set(i for i, j in tree.overlap(other))
        for i in hits:
            groups = me.vertices[me.polygons[i].vertices[0]].groups
            if len(groups):
                counters[k][
                    obj.vertex_groups[max(groups, key=lambda v: v.weight).group].name
                ] += 1
print(counters)
