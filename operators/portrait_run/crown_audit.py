"""Compare native strands to the subdivided scalp in the very same camera."""

from pathlib import Path
import sys
import json
import bpy
import numpy as np


def audit(d):
    bpy.ops.wm.open_mainfile(
        filepath=str(d / "Portrait.blend"), load_ui=False, use_scripts=False
    )
    scene = bpy.context.scene
    head = scene.objects["Portrait"].evaluated_get(
        bpy.context.evaluated_depsgraph_get()
    )
    up = np.array(scene.objects["Front"].matrix_world)[:3, 1]
    mesh = head.to_mesh()
    v = np.empty((len(mesh.vertices), 3), "f")
    mesh.vertices.foreach_get("co", v.ravel())
    head.to_mesh_clear()
    scalp = float(np.max(v @ up)) * 100
    elevations = []
    for obj in scene.objects:
        if obj.type != "CURVES" or obj.hide_render:
            continue
        pts = obj.data.attributes["position"].data
        x = np.empty((len(pts), 3), "f")
        pts.foreach_get("vector", x.ravel())
        mat = np.array(obj.matrix_world)
        heights = (x @ (mat[:3, :3].T @ up) + mat[:3, 3] @ up) * 100
        elevations.append(heights.reshape(len(obj.data.curves), -1).max(1))
    tip = np.percentile(np.concatenate(elevations), [95, 99, 100])
    print(
        d.name,
        json.dumps(
            dict(
                scalp=scalp, tip_p95_p99_max=tip.tolist(), clearance_p99=tip[1] - scalp
            )
        ),
    )


for arg in sys.argv[sys.argv.index("--") + 1 :]:
    audit(Path(arg))
