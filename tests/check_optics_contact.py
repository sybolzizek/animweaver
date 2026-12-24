"""Blender -b study.blend -P check_optics_contact.py -- 'skin object' 35 60 80 95"""
import sys
import bpy
from mathutils.bvhtree import BVHTree

name,*frames=sys.argv[sys.argv.index('--')+1:]
scene=bpy.context.scene
skin=scene.objects[name]
parts=[o for o in scene.objects if not o.hide_render and o.parent and o.parent.name.startswith('Fitted optics')]
assert parts and len({o.parent for o in parts})==1
rig=parts[0].parent.parent
unit=(rig.data.bones['Eye.L'].head_local-rig.data.bones['Eye.R'].head_local).length/64
for frame in map(int,frames):
    scene.frame_set(frame)
    dg=bpy.context.evaluated_depsgraph_get()
    face=BVHTree.FromObject(skin,dg)
    stats={'pad':[],'leg':[],'rim':[],'lens':[]}
    for ob in parts:
        pose=ob.evaluated_get(dg)
        transform=skin.matrix_world.inverted()@pose.matrix_world
        mesh=pose.to_mesh()
        try:
            distances=[]
            for v in mesh.vertices:
                q=transform@v.co
                h,n,_,d=face.find_nearest(q)
                distances.append((d if (q-h).dot(n)>=0 else -d)/unit)
            if ob.type=='MESH':
                group='pad' if ob.name.startswith('Nose pad') else 'lens'
            else:
                spline=ob.data.splines[0]
                depth=[p.co.y for p in spline.points]
                group='leg' if not spline.use_cyclic_u and max(depth)-min(depth)>64*unit else 'rim'
            stats[group].append(round(min(distances),3))
        finally:pose.to_mesh_clear()
    print(frame,stats,flush=True)
    assert len(stats['pad'])==len(stats['leg'])==len(stats['lens'])==2
    assert min(stats['rim']+stats['lens'])>0
    assert all(-.15<=d<=.25 for d in stats['pad']+stats['leg'])
