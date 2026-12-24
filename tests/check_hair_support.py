"""Read-only paired evaluation of the last surface-support modifier."""
import bpy as b, numpy as np
s=b.context.scene
o=s.objects['Fitted hair']
mod=o.modifiers['Surface support']
def positions():
    data=o.evaluated_get(b.context.evaluated_depsgraph_get()).data
    p=np.empty((len(data.points),3),'f')
    data.attributes['position'].data.foreach_get('vector',p.ravel())
    return p.reshape(len(data.curves),-1,3)
for f in (35,58,72,95):
    s.frame_set(f)
    post=positions()
    mod.show_viewport=False
    pre=positions()
    mod.show_viewport=True
    delta=np.linalg.norm(post-pre,axis=2)
    print('Support',f,'strands',np.sum(delta.max(1)>1e-5),'max',delta.max(),'root',delta[:,0].max())
    assert np.isfinite(post).all() and delta[:,0].max()<1e-5

