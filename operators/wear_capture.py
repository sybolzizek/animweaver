"""Capture evaluated cross sections and source pose for layered wear studies."""
import numpy as np
import bpy
from pathlib import Path
from mathutils.bvhtree import BVHTree
import sys,json


def capture(scene,mesh,rig,folder):
    data=mesh.data
    v=np.empty((len(data.vertices),3),'f')
    data.vertices.foreach_get('co',v.ravel())
    tree=BVHTree.FromObject(mesh,bpy.context.evaluated_depsgraph_get())
    frames=np.arange(scene.frame_start,scene.frame_end+1)
    tilt=[]
    for f in frames:
        scene.frame_set(int(f))
        tilt.append(rig.pose.bones['Neck'].matrix_basis.to_euler().y)
    # The armature and socket share the same local units.
    torso=rig.data.bones['Torso']
    neck=rig.data.bones['Neck']
    scale=(torso.head_local-neck.head_local).length
    cx,cy,cz=torso.head_local
    x=np.linspace(cx-1.32*scale,cx+1.32*scale,205)
    z=np.linspace(v[:,2].max(),v[:,2].min(),224)
    sections=[]
    for side in [-1,1]:
        a=np.full((len(z),len(x)),np.nan)
        for j,h in enumerate(z):
            for i,u in enumerate(x):
                hit=tree.ray_cast((u,cy+side*3*scale,h),(0,-side,0))[0]
                if hit is not None:a[j,i]=hit.y
        sections.append(a)
    np.savez(folder/'support.npz',xyz=v,frames=frames,tilt=tilt,x=x,z=z,
             sections=sections,pivot=torso.head_local[:],scale=scale)


if __name__=='__main__':
    d=Path(sys.argv[sys.argv.index('--')+1])
    rec=json.loads((d/'inputs.json').read_text())
    scene=bpy.context.scene
    mesh=scene.objects[rec['surface']]
    if sys.argv[-1]=='layer':
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from operators.wear_bind import garment,ShoulderTrack
        from operators.asset_guard import snapshot,require_unchanged
        state=snapshot(mesh)
        data=dict(np.load(d/'wear.npz'))
        layer=garment(d,data,mesh.parent)
        layer.matrix_parent_inverse=mesh.matrix_parent_inverse.copy()
        layer.matrix_basis=mesh.matrix_basis.copy()
        ShoulderTrack(data).bind(layer)
        require_unchanged(state,mesh)
        scene.render.filepath='//frames/'
        bpy.ops.wm.save_as_mainfile(filepath=str(d/'Wear.blend'),compress=True)
    else:
        capture(scene,mesh,scene.objects[rec['rig']],d)

