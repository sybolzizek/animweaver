"""In Blender factory settings, validate parent transforms and evaluated contact."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy as b,numpy as np
from operators.groom_contact import support,envelope
from operators.groom_finish import read_uniform
from operators.portrait_relief import add_strands

scene=b.context.scene
anchor=b.data.objects.new('Body',None)
scene.collection.objects.link(anchor)
anchor.location=(2,3,1)
anchor.scale=(.4,)*3
b.ops.mesh.primitive_cube_add()
cube=b.context.object
cube.parent=anchor
cube.location=(0,0,-1)
cap=envelope([cube],anchor,((-.8,-.8,-.8),(.8,.8,.8)),resolution=(11,9))
hair=add_strands('Probe',[[[0,0,.6],[0,0,.22],[0,0,-.17]]],.002,b.data.materials.new('Probe'),scene.collection)
hair.parent=anchor
support(hair,cap,reach=.6,gap=.02,axis=(0,0,-2))
for offset in (0.,.06):
    anchor.location.x+=1
    hair.location.z=offset
    b.context.view_layer.update()
    p,_=read_uniform(hair.evaluated_get(b.context.evaluated_depsgraph_get()))
    assert np.allclose(p[0,:2,2],[.6,.22])
    assert .019<p[0,2,2]+offset<.05,p
print('Envelope and evaluated support passed')
