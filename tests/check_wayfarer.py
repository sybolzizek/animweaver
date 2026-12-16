import sys
from pathlib import Path
from collections import Counter
import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.costume_bind import garment_contacts

s = bpy.context.scene
rig = bpy.data.objects["Wayfarer"]
assert len(rig.pose.bones) == 7
ribbon = next(o for o in s.objects if o.get("cache_sample_count") == 72)
tips = []
for n in [1, 18, 32, 44, 58, 72]:
    s.frame_set(n)
    hits = garment_contacts(
        s.objects["Sewn robe"],
        lambda parent, ob: ob.name.startswith(
            ("Lamella", "Plate ", "Crown", "Binding ")
        ),
    )
    print(
        "Audit", n, len(hits), Counter(parent for parent, name, count in hits if count)
    )
    obj = ribbon.evaluated_get(bpy.context.evaluated_depsgraph_get())
    tips.append(np.array(obj.matrix_world @ obj.data.vertices[-1].co))
    assert hits
print("Ribbon travel", np.ptp(tips, axis=0))
assert np.isfinite(tips).all() and np.ptp(tips, axis=0).max() > 0.01
