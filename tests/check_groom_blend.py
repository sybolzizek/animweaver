"""Read-only postflight for a groom with the optional motion study."""
import bpy
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from operators.portrait_run.portrait_groom import installed_surface

s=bpy.context.scene
s.frame_set(1)
mesh=installed_surface(s.objects['Portrait'])
rig=s.objects['Portrait rig']
unit=(rig.data.bones['Eye.L'].head_local-rig.data.bones['Eye.R'].head_local).length/.6
for name in ('Fitted hair','Part growth'):
    obj=s.objects[name]
    assert obj.parent==rig and obj.parent_bone=='Neck' and not obj.hide_render
    h=obj.data
    pts=np.empty((len(h.points),3),'f')
    h.attributes['position'].data.foreach_get('vector',pts.ravel())
    assert np.isfinite(pts).all()
    roots=pts.reshape(len(h.curves),-1,3)[:,0]
    gaps=np.array([mesh.tree.find_nearest(x)[3] for x in roots.tolist()])/unit
    print(name,len(roots),'max gap in solver units',gaps.max())
    assert gaps.max()<.003
obj=s.objects['Fitted hair']
samples=[]
for f in (1,12,22,43,64,78):
    s.frame_set(f)
    ev=obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    samples.append((np.array(ev.matrix_world),np.array(ev.data.points[0].position),
                    np.array(ev.data.points[47].position)))
trans,base,tip=map(np.array,zip(*samples))
print('transform, root, tip changes',np.ptp(trans,axis=0).max(),np.ptp(base,axis=0).max(),np.ptp(tip,axis=0).max())
assert np.ptp(trans,axis=0).max()>.1 and np.ptp(base,axis=0).max()<1.e-5*unit
assert np.ptp(tip,axis=0).max()>.005*unit
