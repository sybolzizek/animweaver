"""Bind captured limb relief to a welded, shape-keyed body without touching its source."""
import bpy
import numpy as np
from mathutils.kdtree import KDTree


def interpolate(cage,field):
    """Use the same subdivision stencils as the source anatomy."""
    copy=cage.copy();copy.data=cage.data.copy()
    bpy.context.scene.collection.objects.link(copy)
    try:
        if len(copy.data.vertices)!=len(field['rest']):raise ValueError('Wrong rest cage')
        chart=field['uv'].copy()
        angle=2*np.pi*(chart[:,0]-.5)
        values=np.column_stack((field['offset'],np.cos(angle),np.sin(angle),chart[:,1],field['weight']))
        for i,col in enumerate(values.T):
            a=copy.data.attributes.new('capture'+str(i),'FLOAT','POINT')
            a.data.foreach_set('value',col.astype('f'))
        me=copy.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        rest=np.empty((len(me.vertices),3),'f')
        me.vertices.foreach_get('co',rest.ravel())
        out=np.empty((7,len(rest)),'f')
        for i,row in enumerate(out):me.attributes['capture'+str(i)].data.foreach_get('value',row)
        return dict(rest=rest,weight=out[6],offset=out[:3].T,
                    uv=np.c_[.5+np.arctan2(out[4],out[3])/(2*np.pi),out[5]])
    finally:
        data=copy.data
        bpy.data.objects.remove(copy,do_unlink=True)
        bpy.data.meshes.remove(data)


def bind(surface,material_index,field,image,*,cage=None):
    if material_index<0:raise ValueError('Missing skin material')
    if cage is not None:field=interpolate(cage,field)
    mesh=surface.data
    tree=KDTree(len(field['rest']))
    for i,p in enumerate(field['rest']):tree.insert(p,i)
    tree.balance()
    rows=[tree.find(v.co) for v in mesh.vertices]
    ids=np.array([r[1] for r in rows])
    active=np.array([r[2]<1e-4 for r in rows])
    weight=field['weight'][ids]*active
    if weight.max()<.5:raise ValueError('Limb and mesh rest spaces differ')
    key=surface.shape_key_add(name='Anatomical relief',from_mix=False)
    coords=np.empty((len(ids),3),'f')
    key.data.foreach_get('co',coords.ravel())
    coords[active]+=field['offset'][ids[active]]
    key.data.foreach_set('co',coords.ravel())
    key.value=1
    uv=mesh.uv_layers.new(name='Limb chart',do_init=False)
    loops=np.empty(len(mesh.loops),'i')
    mesh.loops.foreach_get('vertex_index',loops)
    st=field['uv'][ids[loops]]
    for face in mesh.polygons:
        if face.material_index!=material_index:continue
        u=st[face.loop_start:face.loop_start+face.loop_total,0]
        if np.ptp(u)>.5:u[u<.5]+=1
    uv.data.foreach_set('uv',np.ascontiguousarray(st,'f').ravel())
    attr=mesh.attributes.new(name='Limb coverage',domain='POINT',type='FLOAT')
    attr.data.foreach_set('value',weight.astype('f'))
    mat=mesh.materials[material_index].copy()
    mesh.materials[material_index]=mat
    nodes=mat.node_tree.nodes
    link=mat.node_tree.links.new
    skin=nodes.get('Principled BSDF')
    chart=nodes.new('ShaderNodeUVMap');chart.uv_map=uv.name
    photo=nodes.new('ShaderNodeTexImage')
    photo.image=bpy.data.images.load(str(image));photo.image.colorspace_settings.name='Non-Color'
    photo.image.pack();photo.extension='EXTEND'
    link(chart.outputs[0],photo.inputs[0])
    mask=nodes.new('ShaderNodeAttribute');mask.attribute_name=attr.name
    mix=nodes.new('ShaderNodeMixRGB');mix.blend_type='OVERLAY'
    mix.inputs[1].default_value=skin.inputs['Base Color'].default_value
    link(mask.outputs['Fac'],mix.inputs[0]);link(photo.outputs[0],mix.inputs[2])
    link(mix.outputs[0],skin.inputs['Base Color'])
    height=nodes.new('ShaderNodeMixRGB')
    height.inputs[1].default_value=(.5,.5,.5,1)
    link(mask.outputs['Fac'],height.inputs[0]);link(photo.outputs[0],height.inputs[2])
    bump=nodes.new('ShaderNodeBump');bump.inputs['Distance'].default_value=.003
    bump.inputs['Strength'].default_value=.36
    link(height.outputs[0],bump.inputs['Height'])
    if skin.inputs['Normal'].is_linked:link(skin.inputs['Normal'].links[0].from_socket,bump.inputs['Normal'])
    link(bump.outputs[0],skin.inputs['Normal'])
    rough=nodes.new('ShaderNodeMapRange')
    rough.inputs[3].default_value=.55;rough.inputs[4].default_value=.26
    link(height.outputs[0],rough.inputs[0]);link(rough.outputs[0],skin.inputs['Roughness'])
    skin.inputs['Subsurface Weight'].default_value=.15
    skin.inputs['Subsurface Scale'].default_value=.01
    skin.inputs['Coat Weight'].default_value=.09
    return key
