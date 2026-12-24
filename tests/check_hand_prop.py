"""Check evaluated fingertip clearances and guard silhouette in physical mm."""
import sys,bpy,numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
from mathutils.bvhtree import BVHTree
from bpy_extras.object_utils import world_to_camera_view

archive,body,guard,handle,flame=sys.argv[sys.argv.index('--')+1:]
scene=bpy.context.scene
skin,shell,prop,source=[scene.objects[name] for name in (body,guard,handle,flame)]
data=np.load(archive)
tree=KDTree(len(data['rest']))
for i,x in enumerate(data['rest']):tree.insert(x,i)
tree.balance()
idx=[tree.find(v.co)[1] for v in skin.data.vertices]
weights=data['Rfinger'].sum(1)[:,idx]
keep=weights.max(0)>.35
labels=weights[:,keep].argmax(0)
height=float(data['height'])
radius=data['profile'][0]*height
p=np.empty((len(idx),3),'f')
for frame in range(scene.frame_start,scene.frame_end+1):
    scene.frame_set(frame)
    dg=bpy.context.evaluated_depsgraph_get()
    ev=skin.evaluated_get(dg)
    ev.data.vertices.foreach_get('co',p.ravel())
    m=np.asarray(prop.matrix_world.inverted()@ev.matrix_world)
    q=p[keep]@m[:3,:3].T+m[:3,3]
    d=np.maximum(np.linalg.norm(q[:,:2],axis=1)-radius,np.abs(q[:,2])-height/2)
    mm=1000*prop.matrix_world.to_scale().x
    gaps=[round(float(mm*d[labels==j].min()),2) for j in range(5)]
    bvh=BVHTree.FromObject(shell,dg)
    inv=shell.matrix_world.inverted()
    origin=inv@scene.camera.matrix_world.translation
    def visible(x):
        direction=x-origin
        return int(bvh.ray_cast(origin,direction.normalized(),direction.length)[0] is None)
    # Evaluate the center of each cross-section, including airflow shape keys.
    mesh=source.evaluated_get(dg).data
    flame_points=np.array([v.co[:] for v in mesh.vertices]).reshape(-1,48,3).mean(1)
    samples=[inv@source.matrix_world@Vector(x) for x in flame_points]
    clearance=min(bvh.find_nearest(x)[3] for x in samples)*1000*shell.matrix_world.to_scale().x
    seen=sum(map(visible,samples))/len(samples)
    print('REACH',frame,*gaps,round(clearance,1),round(seen,2),flush=True)
