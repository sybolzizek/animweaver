"""Orient a limb photograph in a chosen pose, then store it in skin rest space."""
import numpy as np
import bpy
from mathutils import Vector

def register(obj,slot,bone,camera,image,weights,*,metal=False):
    me=obj.data
    a=np.array(bone.bone.head_local)
    axis=np.array(bone.bone.tail_local)-a
    length=np.linalg.norm(axis)
    axis/=length
    view=bone.id_data.matrix_world.inverted()@camera.matrix_world.translation-bone.head
    normal=np.array((bone.bone.matrix_local@bone.matrix.inverted()).to_3x3()@view)
    normal-=axis*(axis@normal)
    normal/=np.linalg.norm(normal)
    horizontal=np.cross(axis,normal)
    p=np.empty((len(me.vertices),3),'f')
    me.vertices.foreach_get('co',p.ravel())
    q=p-a
    t=(q@axis)/length
    x=q@horizontal
    y=q@normal
    r=np.hypot(x,y).clip(.001)
    # A single view has no authority on the inside of a limb.
    weight=np.clip(y/r*3,0,1)*np.clip(weights*1.6,0,1)*np.clip((1.035-t)*18,0,1)*np.clip((t+.035)*18,0,1)
    if weight.max()<.8:raise ValueError('No broadside support')
    coord=np.stack([.5+.495*x/r,1-t,np.zeros(len(t))],1)
    chart=me.attributes.new('Registered strip','FLOAT_VECTOR','POINT')
    chart.data.foreach_set('vector',np.ascontiguousarray(coord,'f').ravel())
    attr=me.attributes.new('Strip coverage','FLOAT','POINT')
    attr.data.foreach_set('value',weight.astype('f'))
    mat=me.materials[slot].copy();me.materials[slot]=mat
    g=mat.node_tree
    new=g.nodes.new;link=g.links.new
    bs=g.nodes.get('Principled BSDF')
    def combine(socket,signal,blend='MIX'):
        node=new('ShaderNodeMixRGB');node.blend_type=blend
        link(mask,node.inputs[0])
        if socket.is_linked:link(socket.links[0].from_socket,node.inputs[1])
        elif socket.type=='VALUE':node.inputs[1].default_value=(*([socket.default_value]*3),1)
        else:node.inputs[1].default_value=socket.default_value
        link(signal,node.inputs[2]);link(node.outputs[0],socket)
    node=new('ShaderNodeAttribute');node.attribute_name=chart.name
    tex=new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(image))
    tex.image.colorspace_settings.name='sRGB' if metal else 'Non-Color'
    tex.image.pack();tex.extension='EXTEND'
    link(node.outputs['Vector'],tex.inputs[0])
    node=new('ShaderNodeAttribute');node.attribute_name=attr.name
    mask=node.outputs['Fac']
    combine(bs.inputs['Base Color'],tex.outputs[0],'MIX' if metal else 'OVERLAY')
    rough=new('ShaderNodeMapRange');rough.inputs[3].default_value=.42 if metal else .53
    rough.inputs[4].default_value=.15 if metal else .26
    link(tex.outputs[0],rough.inputs[0])
    combine(bs.inputs['Roughness'],rough.outputs[0])
    bump=new('ShaderNodeBump');bump.inputs['Distance'].default_value=.02 if metal else .004
    link(mask,bump.inputs['Strength']);link(tex.outputs[0],bump.inputs['Height'])
    if bs.inputs['Normal'].is_linked:link(bs.inputs['Normal'].links[0].from_socket,bump.inputs['Normal'])
    link(bump.outputs[0],bs.inputs['Normal'])
