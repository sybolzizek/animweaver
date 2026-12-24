"""Run in Blender. The fitted mesh must survive non-neutral bind and root scale."""
import bpy as b
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from operators.costume_bind import bind_posed,character_root
from operators.rain_groom import layered_locks
b.ops.wm.read_factory_settings(use_empty=True)
b.ops.object.armature_add(enter_editmode=True)
r=b.context.object
k=r.data.edit_bones.new('Extra')
k.head=(0,0,1)
k.tail=(0,0,2)
b.ops.object.mode_set(mode='OBJECT')
r.pose.bones['Extra'].rotation_mode='XYZ'
r.pose.bones['Extra'].rotation_euler.x=.47
b.ops.mesh.primitive_cube_add(size=.22,location=(0,.14,1))
o=b.context.object
p=np.array([o.matrix_world@v.co for v in o.data.vertices])
w=np.linspace(0,1,len(p))
bind_posed(o,r,{'Bone':w,'Extra':1-w})
character_root(r,1.13)
ev=o.evaluated_get(b.context.evaluated_depsgraph_get())
np.testing.assert_allclose([ev.matrix_world@v.co for v in ev.data.vertices],p*1.13,atol=1e-6)
g=np.arange(24).reshape(2,4,3)
a=layered_locks(g,groups=3,count=7)
assert a.shape==(21,24,3) and np.isfinite(a).all()
print("PASS posed skin and locks")
