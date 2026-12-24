"""Create a removable upper limb layer from a registered multi-view chart."""
import bpy,bmesh
import numpy as np


def build(body,data,folder,parent):
    source=body.copy()
    source.data=body.data.copy()
    source.hide_render=False
    bpy.context.scene.collection.objects.link(source)
    source.hide_set(False)
    angle,y=data['uv'].T
    for i,col in enumerate((np.sin(angle),np.cos(angle),y,data['region'])):
        attr=source.data.attributes.new('Limb chart '+str(i),'FLOAT','POINT')
        attr.data.foreach_set('value',np.ascontiguousarray(col,'f'))
    for m in source.modifiers:
        if m.type=='SUBSURF':m.levels=m.render_levels=3
    bpy.context.view_layer.update()
    dg=bpy.context.evaluated_depsgraph_get()
    mesh=bpy.data.meshes.new_from_object(source.evaluated_get(dg),depsgraph=dg,preserve_all_data_layers=True)
    bpy.data.objects.remove(source,do_unlink=True)
    def image(field):
        im=bpy.data.images.load(str(folder/(field+'.png')),check_existing=True)
        if field!='RGB':im.colorspace_settings.name='Non-Color'
        im.pack()
        return im
    def sample(im,uv):
        w,h=im.size
        values=np.empty(w*h*4,'f');im.pixels.foreach_get(values)
        i,j=(uv*[w-1,h-1]).astype(int).T
        return values.reshape(h,w,4)[j,i,0]
    result=np.zeros((4,len(mesh.vertices)),'f')
    for i,row in enumerate(result):
        mesh.attributes['Limb chart '+str(i)].data.foreach_get('value',row)
    sin,cos,y,confidence=result
    u=(np.arctan2(sin,cos)/(2*np.pi)+.25)%1
    uv=np.stack([u,1-y.clip(0,1)],1)
    active=(confidence>.25)&(sample(image('Support'),uv)>.5)&(y<1)&(y>0)
    unit=float(data['scale'])
    height=sample(image('Relief'),uv)
    bm=bmesh.new()
    bm.from_mesh(mesh)
    layer=bm.loops.layers.uv.new('Wrap')
    # Preserve a true gap at the unseen, inward-facing edge of the chart.
    remove=[]
    for f in bm.faces:
        idx=[v.index for v in f.verts]
        if not active[idx].all() or np.ptp(u[idx])>.5:
            remove.append(f);continue
        for loop in f.loops:loop[layer].uv=uv[loop.vert.index]
        f.material_index=0
    bmesh.ops.delete(bm,geom=remove,context='FACES')
    bmesh.ops.delete(bm,geom=[v for v in bm.verts if not v.link_faces],context='VERTS')
    if not bm.faces:raise ValueError('No registered faces on this limb')
    bm.normal_update()
    for v in bm.verts:
        v.co+=v.normal*unit*(.023+.018*float(height[v.index]))
    border=[v for v in bm.verts if v.is_boundary]
    for _ in range(3):
        bmesh.ops.smooth_vert(bm,verts=border,factor=.4,use_axis_x=True,use_axis_y=True,use_axis_z=True)
    bm.to_mesh(mesh);bm.free()
    mesh.materials.clear()
    mesh.uv_layers.active=mesh.uv_layers['Wrap']
    mat=bpy.data.materials.new('Registered plating')
    mat.use_nodes=True
    g=mat.node_tree
    bs=g.nodes.get('Principled BSDF')
    bs.inputs['Metallic'].default_value=.69
    bs.inputs['Coat Weight'].default_value=.32
    uvnode=g.nodes.new('ShaderNodeUVMap');uvnode.uv_map='Wrap'
    for key in ('RGB','Rough','Relief'):
        tex=g.nodes.new('ShaderNodeTexImage');tex.image=image(key)
        g.links.new(uvnode.outputs[0],tex.inputs[0])
        if key=='Relief':
            bump=g.nodes.new('ShaderNodeBump')
            bump.inputs['Distance'].default_value=.009*unit
            bump.inputs['Strength'].default_value=.5
            g.links.new(tex.outputs[0],bump.inputs['Height'])
            g.links.new(bump.outputs[0],bs.inputs['Normal'])
        else:
            g.links.new(tex.outputs[0],bs.inputs['Base Color' if key=='RGB' else 'Roughness'])
    mesh.materials.append(mat)
    shell=bpy.data.objects.new('Upper limb | reference shell',mesh)
    bpy.context.scene.collection.objects.link(shell)
    shell.parent=parent
    shell.modifiers.new('Inner plate','SOLIDIFY').thickness=.021*unit
    return shell

