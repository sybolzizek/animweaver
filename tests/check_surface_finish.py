from pathlib import Path
import bpy
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators import surface_finish as sf

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(location=(0, 0, 1.25))
o = bpy.context.object
bpy.context.view_layer.update()
assert abs(sf.extend_base(o, 0, max_gap=0.4) - 0.25) < 1e-5
sf.refine_static(o, spacing=0.6)
assert len(o.data.vertices) > 8
sf.edge_finish(o, np.full(len(o.data.vertices), 0.012))
bpy.ops.mesh.primitive_cube_add(location=(1.8, 0, 1.1))
q = bpy.context.object
sf.refine_static(q, spacing=0.1, voxel=True)
assert len(q.data.vertices) > 8
s = bpy.context.scene
a = sf.audit_layers(s, o, [q], [2])
assert a[2][q.name] > 0 and s.frame_current == 1
print("finish OK")
