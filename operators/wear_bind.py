"""Transfer a measured clavicle track to layered body, support and garment geometry."""
import bpy
import numpy as np
from mathutils.kdtree import KDTree


def socket_binding(obj,head,rig):
    """Recover propagated FLAME weights in BMesh order and fade at the welded ring."""
    if len(obj.vertex_groups):raise ValueError('Expected newly joined skin')
    groups=[obj.vertex_groups.new(name=g.name) for g in head.vertex_groups]
    deform={g.index for g in head.vertex_groups if g.name in rig.data.bones}
    torso=obj.vertex_groups['Torso']
    alpha=np.empty(len(obj.data.vertices),'f')
    obj.data.attributes['Socket blend'].data.foreach_get('value',alpha)
    fixed=[]
    for v in obj.data.vertices:
        weights=[(g.group,g.weight) for g in v.groups if g.group in deform]
        if not weights:
            fixed.append(v.index)
        elif alpha[v.index]>0:
            t=alpha[v.index]
            for i,w in weights:groups[i].add([v.index],float((1-t)*w),'REPLACE')
            torso.add([v.index],float(t),'ADD')
    if fixed:torso.add(fixed,1,'REPLACE')
    obj.parent=rig
    arm=obj.modifiers.new('Socket | head and neck','ARMATURE')
    original=next(m for m in head.modifiers if m.type=='ARMATURE')
    arm.object=rig
    arm.use_deform_preserve_volume=original.use_deform_preserve_volume


class ShoulderTrack:
    def __init__(self,data):
        self.data=dict(data)
        self.tree=KDTree(len(data['xyz']))
        for i,p in enumerate(data['xyz']):self.tree.insert(p,i)
        self.tree.balance()

    def bind(self,obj,*,body=False):
        data=self.data
        v=np.empty((len(obj.data.vertices),3),'f')
        obj.data.vertices.foreach_get('co',v.ravel())
        chosen=np.arange(len(v))
        if body:
            head_group=obj.vertex_groups['Neck'].index
            chosen=np.array([p.index for p in obj.data.vertices
                            if not any(g.group==head_group and g.weight>.001 for g in p.groups)])
        hits=np.array([[(i,r) for _,i,r in self.tree.find_n(co,8)] for co in v[chosen]])
        ids=hits[:,:,0].astype(int)
        w=1/(hits[:,:,1]**2+(.032*data['scale'])**2)
        w/=w.sum(1,keepdims=True)
        if obj.data.shape_keys is None:obj.shape_key_add(name='Rest')
        for i in ('0','1'):
            motion=data['rotation'+i]
            drive=data['drive'+i]
            idx=np.argmax(abs(data['tilt']-data['tilt'][0]))
            if abs(data['tilt'][idx]-data['tilt'][0])<1.e-6:continue
            delta=motion[idx]-np.eye(4)
            strength=(data['weight'+i][ids]*w).sum(1)
            x=v[chosen]@delta[:3,:3].T+delta[:3,3]
            response=(data['corr'+i][ids]*w[:,:,None]).sum(1)
            yaw=(data['tilt']-data['tilt'][0])/(data['tilt'][idx]-data['tilt'][0])
            for label,offset,track in [('Clavicle',x*strength[:,None],yaw),('Section volume',response,drive)]:
                points=v.copy()
                points[chosen]+=offset
                key=obj.shape_key_add(name=label+' '+i,from_mix=False)
                key.slider_min=-1
                key.data.foreach_set('co',points.ravel())
                for f,k in zip(data['frames'],track):
                    key.value=float(k);key.keyframe_insert('value',frame=int(f))


def fabric(folder,tag,metal=False):
    m=bpy.data.materials.new(tag+(' hardware' if metal else ' woven shell'))
    m.use_nodes=True
    graph=m.node_tree;nodes=graph.nodes;link=graph.links.new
    bs=nodes.get('Principled BSDF')
    for i,field in enumerate(['color','height','rough']):
        image=bpy.data.images.load(str(folder/(tag+'-'+field+'.png')),check_existing=True)
        if field!='color':image.colorspace_settings.name='Non-Color'
        if not image.packed_file:image.pack()
        tex=nodes.new('ShaderNodeTexImage');tex.image=image
        tex.location=(-640,400-300*i);tex.extension='EXTEND'
        if not i:link(tex.outputs[0],bs.inputs['Base Color'])
        elif i==1:
            bump=nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.45
            bump.inputs['Distance'].default_value=.012
            link(tex.outputs[0],bump.inputs['Height']);link(bump.outputs[0],bs.inputs['Normal'])
        else:link(tex.outputs[0],bs.inputs['Roughness'])
    if metal:
        link0=bs.inputs['Roughness'].links[0]
        graph.links.remove(link0)
        bs.inputs['Roughness'].default_value=.31
        bs.inputs['Metallic'].default_value=.84
    else:
        bs.inputs['Sheen Weight'].default_value=.095
    return m


def garment(folder,data,parent):
    """Share vertices at the shoulder but keep separate UV corners and fabrics."""
    verts=[];faces=[];polys=[];materials=[];indices=[]
    shared={}
    for tag in ('front','back'):
        p=data[tag+'Points']
        uv=data[tag+'UV']
        for layer in ('Mask','Metal'):
            if tag+layer not in data:continue
            metal=layer=='Metal'
            mask=data[tag+layer]
            if not mask.any():continue
            materials.append(fabric(folder,tag,metal))
            local={}
            for j,i in zip(*np.where(mask[1:,1:]&mask[1:,:-1]&mask[:-1,:-1]&mask[:-1,1:])):
                corners=[(j,i),(j+1,i),(j+1,i+1),(j,i+1)]
                if tag=='back':corners=corners[::-1]
                tri=[]
                for a,c in corners:
                    lookup=shared if a==0 and not metal else local
                    if (a,c) not in lookup:
                        lookup[a,c]=len(verts)
                        verts.append(p[a,c]+([0,-.052,0] if metal else np.zeros(3)))
                    tri.append(lookup[a,c])
                faces.append(tri);polys.extend(uv[a,c] for a,c in corners)
                indices.append(len(materials)-1)
    me=bpy.data.meshes.new('Calibrated charts')
    me.from_pydata(verts,[],faces);me.update()
    me.uv_layers.new(name='Reference UV').data.foreach_set('uv',np.asarray(polys,'f').ravel())
    for mat in materials:me.materials.append(mat)
    me.polygons.foreach_set('material_index',np.asarray(indices,'i'))
    me.polygons.foreach_set('use_smooth',np.ones(len(faces),bool))
    ob=bpy.data.objects.new('Layered garment',me)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent=parent
    sm=ob.modifiers.new('Chart relaxation','SMOOTH');sm.factor=.57;sm.iterations=3
    sub=ob.modifiers.new('Edge refinement','SUBSURF');sub.levels=1;sub.render_levels=1
    depth=ob.modifiers.new('Textile depth','SOLIDIFY');depth.thickness=.034;depth.offset=0
    return ob

