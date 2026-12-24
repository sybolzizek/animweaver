"""Keep render geometry and shading separate from the animation carrier (Blender)."""
import numpy as np

def evaluated_layer(objects, depsgraph, collection, to_local):
    """Take an independent render snapshot at the evaluated frame.
    Keep unmodified hair as native curves. Mesh conversion retains corner UVs,
    material slots and evaluated topology. Keep local object texture coordinates.
    """
    import bpy
    out={}
    for src in objects:
        ev=src.evaluated_get(depsgraph)
        if src.type=='CURVES':
            if len(src.modifiers):raise ValueError('Bake hair modifiers first: '+src.name)
            data=src.data.copy()
            if data.surface:data.surface=None
        else:
            data=bpy.data.meshes.new_from_object(ev,preserve_all_data_layers=True,depsgraph=depsgraph)
            if not data.polygons:raise ValueError('Empty snapshot: '+src.name)
        data.animation_data_clear()
        for j,slot in enumerate(src.material_slots):
            if j<len(data.materials) and slot.material:data.materials[j]=slot.material
        obj=bpy.data.objects.new(src.name+' | render',data)
        obj.matrix_world=to_local@ev.matrix_world
        obj['source_object']=src.name
        for key in ('visible_camera','visible_shadow','visible_glossy','visible_diffuse','visible_transmission','visible_volume_scatter'):
            setattr(obj,key,getattr(src,key))
        out[src.name]=obj
    for ob in out.values():collection.objects.link(ob)
    bpy.context.view_layer.update()
    return out

def bind_rest_position(obj, socket, *, transform=None, name="Rest position"):
    """Feed a material input fixed authoring coordinates through deformation.

    Use on an owned mesh/material, before posing. Supply the original model
    transform when the shader mask was authored in a different coordinate space.
    Only the selected input is changed, leaving actual world-space shading intact.
    """
    me=obj.data
    if me.users!=1 or socket.type!='VECTOR':
        raise ValueError("Requires a single-user mesh and a vector socket")
    if me.attributes.get(name):
        raise ValueError("Rest attribute already exists")
    p=np.empty(len(me.vertices)*3,'f')
    me.vertices.foreach_get('co',p)
    if transform is not None:
        m=np.asarray(transform)
        p=(p.reshape(-1,3)@m[:3,:3].T+m[:3,3]).astype('f').ravel()
    attr=me.attributes.new(name,'FLOAT_VECTOR','POINT')
    attr.data.foreach_set('vector',p)
    tree=socket.id_data
    source=tree.nodes.new('ShaderNodeAttribute')
    source.attribute_name=attr.name
    source.location=(socket.node.location.x-230,socket.node.location.y-160)
    tree.links.new(source.outputs['Vector'],socket)
    return attr

def mount_rest(obj,rig,bone):
    """Bind an object's full local transform to a bone at rest, even in pose mode."""
    from mathutils import Matrix
    b=rig.data.bones[bone]
    basis=obj.matrix_world.copy()
    obj.parent=rig;obj.parent_type='BONE';obj.parent_bone=bone
    obj.matrix_parent_inverse=(rig.matrix_world@b.matrix_local@Matrix.Translation((0,b.length,0))).inverted()
    obj.matrix_basis=basis

def points(obj,space):
    p=np.empty(len(obj.data.vertices)*3,'f');obj.data.vertices.foreach_get('co',p)
    M=np.asarray(space.matrix_world.inverted()@obj.matrix_world)
    return p.reshape(-1,3)@M[:3,:3].T+M[:3,3]

def armature(obj,rig,linear=None):
    from .rigify_fit import layered_skin
    mod=obj.modifiers.new('Render deformation','ARMATURE')
    mod.object=rig;mod.use_deform_preserve_volume=True
    if linear is not None and np.max(linear)>0:layered_skin(obj,rig,linear)

def field(obj,key,v,levels=128):
    units=np.rint(np.asarray(v)*levels)
    g=obj.vertex_groups.new(name=key)
    for level in np.unique(units):
        if level>0:g.add(np.flatnonzero(units==level).tolist(),level/levels,'REPLACE')
    return g

class Carrier:
    """Partition a skin by source region before sampling. Query undeformed landmarks
    to avoid rebinding a fitted hem or cuff to an adjacent layer."""
    def __init__(self,proxy,rig,landmarks):
        self.rig=rig
        self.p=np.asarray(landmarks)
        if self.p.shape!=(len(proxy.data.vertices),3):raise ValueError('Carrier topology mismatch')
        self.groups=[g.name for g in proxy.vertex_groups]
        self.rows=proxy.data.vertices
        self.delta=points(proxy,rig)-self.p
        self.cache={}

    def patch(self,key,indices):
        from mathutils.kdtree import KDTree
        ids=np.asarray(indices,int)
        if len(ids)==0:raise ValueError('Empty patch')
        tree=KDTree(len(ids))
        names={};data=[]
        for i,j in enumerate(ids):
            tree.insert(self.p[j],i)
            row=[]
            for g in self.rows[int(j)].groups:
                name=self.groups[g.group]
                row.append((names.setdefault(name,len(names)),g.weight))
            data.append(row)
        tree.balance()
        a=np.zeros((len(ids),len(names)),'f')
        for i,row in enumerate(data):
            for k,w in row:a[i,k]=w
        self.cache[key]=(tree,list(names),a,ids)

    def bind(self,obj,key,*,rigid=False,neighbors=1,limit=None,adjust=True):
        tree,names,a,ids=self.cache[key]
        p=points(obj,self.rig)
        samples=p.mean(0,keepdims=True) if rigid else p
        if neighbors==1:
            hits=[tree.find(v) for v in samples]
            ix=np.fromiter((v[1] for v in hits),int)
            dist=np.fromiter((v[2] for v in hits),float)
            rows=a[ix]
        else:
            ix=np.empty((len(samples),neighbors),int);ds=np.empty_like(ix,float)
            for i,v in enumerate(samples):
                for j,(_,num,d) in enumerate(tree.find_n(v,neighbors)):
                    ix[i,j]=num;ds[i,j]=d
            w=1/(ds**2+1e-6)
            rows=np.einsum('ij,ijk->ik',w/w.sum(axis=1,keepdims=True),a[ix])
            dist=ds.min(axis=1)
        if limit is not None and dist.max()>limit:raise ValueError((obj.name,dist.max()))
        if rigid:rows=np.broadcast_to(rows,(len(p),len(names)))
        if adjust and not rigid:
            delta=self.delta[ids[ix] if neighbors==1 else ids[ix[:,0]]]
            if np.any(delta):
                M=np.array(obj.matrix_world.inverted()@self.rig.matrix_world)[:3,:3]
                co=np.empty(len(p)*3,'f');obj.data.vertices.foreach_get('co',co)
                obj.data.vertices.foreach_set('co',(co.reshape(-1,3)+delta@M.T).astype('f').ravel())
                obj.data.update()
        linear=None;bands=None;total=np.zeros(len(p))
        for name,v in zip(names,rows.T):
            if name=='Linear influence':linear=v
            elif name=='Joint detail':bands=v
            elif name in self.rig.data.bones and self.rig.data.bones[name].use_deform:
                field(obj,name,v);total+=v
        if np.any(total<.9):raise ValueError('Incomplete carrier: '+obj.name)
        armature(obj,self.rig,linear)
        if bands is not None and bands.max()>0 and neighbors==1 and not rigid:
            g=field(obj,'Joint detail',bands)
            mod=obj.modifiers.new('Joint detail','CORRECTIVE_SMOOTH');mod.vertex_group=g.name
            mod.iterations=4;mod.factor=.38;mod.smooth_type='LENGTH_WEIGHTED'
        obj['transfer_distance_max']=float(dist.max())
        return dist


