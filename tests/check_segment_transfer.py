"""Run in Blender with an open body study and -- path/to/Rigify-source.blend."""

import sys
import bpy
from math import degrees

with bpy.data.libraries.load(sys.argv[-1]) as (_, dst):
    dst.objects = ["rig"]
source = dst.objects[0]
scene = bpy.context.scene
targets = [o for o in scene.objects if o.type == "ARMATURE"]
assert targets
scene.collection.objects.link(source)
for rig in targets:
    errors = []
    for f in (1, 26, 48, 72, 96):
        scene.frame_set(f)
        for side in "LR":
            for key, src in zip(
                ("upperleg", "lowerleg", "upperarm", "lowerarm"),
                ("thigh", "shin", "upper_arm", "forearm"),
            ):
                pb = rig.pose.bones
                v = pb[key + "02." + side].tail - pb[key + "01." + side].head
                ref = source.pose.bones["DEF-" + src + "." + side]
                errors.append(degrees(v.angle(ref.tail - ref.head)))
    print(rig.name, max(errors))
    assert max(errors) < 1.0
