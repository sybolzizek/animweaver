"""Run with blender -b --factory-startup --python-exit-code 1 -P this_file."""
from pathlib import Path
import sys
import bpy,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from operators.rigify_fit import basic_rig,world_fk,surface_skin,layered_skin,rebind_footwear

def smoke():
    points=np.array([[0,0,0],[1,0,0],[.5,0,0]],float)
    w=surface_skin(points,{'A':[1,0,.5],'B':[0,1,.5]},points,samples=2)
    np.testing.assert_allclose(w['A']+w['B'],1)
    try:surface_skin(points,{'A':[1,0,.5]},points)
    except ValueError:pass
    else:raise AssertionError('Unweighted source')
    spine=np.array([[0,-.02,.90],[0,.015,.98],[0,.01,1.06],[0,-.01,1.22],
                    [0,0,1.4],[0,-.01,1.45],[0,-.03,1.5],[0,-.03,1.69]])
    arms=np.array([[.024,-.02,1.3],[.159,-.02,1.34],[.237,0,1.14],[.302,-.13,.944],[.334,-.2,.822]])
    legs=np.array([[.097,-.017,.90],[.134,-.046,.49],[.16,-.03,.08],[.16,-.158,.029],[.16,-.22,.023]])
    heels=np.array([[.12,.031,0],[.20,.031,0]])
    sides={s:[v*[k,1,1] for v in (arms,legs,heels)] for s,k in [('L',1),('R',-1)]}
    rig=basic_rig(spine,sides)
    world_fk(rig,{'foot_fk.L':np.eye(3)},1,{})
    mesh=bpy.data.meshes.new('Shoe test')
    mesh.from_pydata([(.16,-.149,.19),(.16,-.22,0),(.16,.03,.004)],[],[(0,1,2)])
    o=bpy.data.objects.new('Shoe test',mesh);bpy.context.scene.collection.objects.link(o)
    old=o.vertex_groups.new(name='DEF-hand.L');old.add([0,1,2],1.,'REPLACE')
    mod=o.modifiers.new('DQ','ARMATURE');mod.object=rig;mod.use_deform_preserve_volume=True
    layered_skin(o,rig,np.array([.5,0,0]))
    rebind_footwear(o,rig,[0,1,2],'L',collar=(.02,.07))
    for v in mesh.vertices:
        ws={o.vertex_groups[g.group].name:g.weight for g in v.groups if o.vertex_groups[g.group].name.startswith('DEF-')}
        assert 'DEF-hand.L' not in ws and abs(sum(ws.values())-1)<1e-7
    assert sum(g.weight for g in mesh.vertices[0].groups if o.vertex_groups[g.group].name.startswith('DEF-shin.L'))==1.
    assert o.vertex_groups['DEF-toe.L'].weight(1)==1.
    assert o.vertex_groups['DEF-foot.L'].weight(2)==1.
    print('Rigify fit and partition OK')
if __name__=='__main__':smoke()

