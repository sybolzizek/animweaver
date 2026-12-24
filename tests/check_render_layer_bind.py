"""Run in Blender with --factory-startup --python-exit-code 1."""
import sys,bpy as b,numpy as np
from mathutils import Matrix
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from operators.render_layer_bind import evaluated_layer,mount_rest,points,Carrier,bind_rest_position

def test_layer():
    s=b.context.scene
    b.ops.object.armature_add()
    rig=b.context.object
    bone=rig.pose.bones[0]
    b.ops.mesh.primitive_plane_add(size=.2,location=(.4,-.01,.5))
    base=b.context.object
    base.data.materials.append(b.data.materials.new('Original'))
    g=base.vertex_groups.new(name=bone.name);g.add([0,1,2,3],1,'REPLACE')
    before=points(base,rig)
    c=b.data.collections.new('Render');s.collection.children.link(c)
    dg=b.context.evaluated_depsgraph_get()
    shell=evaluated_layer([base],dg,c,Matrix.Identity(4))[base.name]
    assert shell.data!=base.data and shell.active_material==base.active_material
    assert len(shell.data.uv_layers)==len(base.data.uv_layers)>0
    carrier=Carrier(base,rig,before)
    carrier.patch('layer',range(4))
    carrier.bind(shell,'layer',limit=1.e-6)
    mat=shell.active_material
    mat.use_nodes=True
    socket=mat.node_tree.nodes.new('ShaderNodeSeparateXYZ').inputs[0]
    attr=bind_rest_position(shell,socket,transform=shell.matrix_world.copy())
    assert socket.links[0].from_node.attribute_name==attr.name
    button=b.data.objects.new('Button',None);c.objects.link(button)
    button.location=(.2,.1,.6)
    b.context.view_layer.update()
    mount_rest(button,rig,bone.name)
    b.context.view_layer.update()
    np.testing.assert_allclose(button.matrix_world.translation,[.2,.1,.6],atol=1e-6)
    bone.location.x=.25
    b.context.view_layer.update()
    ev=shell.evaluated_get(b.context.evaluated_depsgraph_get())
    after=points(ev,rig)
    np.testing.assert_allclose(after,before+[.25,0,0],atol=1e-6)
    stored=np.array([v.vector[:] for v in ev.data.attributes[attr.name].data])
    np.testing.assert_allclose(stored,before,atol=1e-6)
    np.testing.assert_allclose(button.matrix_world.translation,[.45,.1,.6],atol=1e-6)
    print('Passed render binding')
if __name__=='__main__':test_layer()
