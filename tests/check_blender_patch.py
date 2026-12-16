import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'operators/surface_edit'))
import bpy
from blender_patch import refine_patch, aperture_sections, guarded_displacement
from blender_snapshot import exclusive_stages, snapshot
import numpy as np
m=bpy.data.objects['Cube'].data
result=refine_patch(m,np.array([v.co.z>0 for v in m.vertices]),2)
assert result['nonmanifold_after']==0 and len(m.vertices)>8
m.calc_loop_triangles()
assert all(t.area > 1e-9 for t in m.loop_triangles)
p=np.array([v.co[:] for v in m.vertices])
d=np.zeros_like(p);d[0]=10*(p[1]-p[0])
q,step=guarded_displacement(m,p,d)
assert 0<step<1
v=np.array([[0,-1,1],[1,-1,1],[0,2,1],[1,2,1]])
s=aperture_sections(v,np.array([[0,1],[2,3]]),[.5],(-3,3),0)
assert np.allclose(s[0,:,1],[-1,2])
# Absolute snapshots can arrive with every non-basis key at full strength.
obj = bpy.data.objects['Cube']
states = {'Rest': p, 'First': p + [0.1, 0, 0], 'Second': p + [0, 0.2, 0]}
for name, xyz in states.items():
    key = obj.shape_key_add(name=name, from_mix=False)
    key.data.foreach_set('co', xyz.astype('f').ravel())
    key.value = 1
assert not np.allclose(snapshot(obj)['positions'], states['Second'])
exclusive_stages(obj, states)
for i in (1, 2, 0, 2):
    obj['Stage'] = i
    obj.update_tag()
    np.testing.assert_allclose(snapshot(obj)['positions'], list(states.values())[i], atol=1e-6)
print('patch tests passed')

from blender_snapshot import copy_static_camera
source = bpy.data.objects.new("Unlinked camera", bpy.data.cameras.new("Source"))
source.location = (3., -6., 1.)
source.rotation_euler = (1.4, .03, .4)
source.data.lens = 83
target = bpy.context.scene.objects["Camera"]
copy_static_camera(source, target)
np.testing.assert_allclose(target.matrix_world, source.matrix_basis, atol=1e-6)
assert target.data != source.data and target.data.lens == 83
source.parent = obj
with np.testing.assert_raises(ValueError):
    copy_static_camera(source, target)
print("static camera transfer passed")
