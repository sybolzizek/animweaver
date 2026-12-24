"""Bind restored limbs and accessory surfaces to a common dual-quaternion reach rig."""
import bpy
import numpy as np
from mathutils import Matrix,Vector
from mathutils.kdtree import KDTree
from .grip_ik import reach

def cage(body,data):
    me=bpy.data.meshes.new('Extended anatomical support')
    p=data['rest'];f=data['faces']
    region=np.maximum(data['Lweight'].sum(1),data['Rweight'].sum(1))
    keep=(p[f,2].max(1)<-.68)&((p[f,2].min(1)>-5.8)|(region[f].max(1)>.01))
    me.from_pydata(p,[],f[keep])
    me.materials.append(body.data.materials[0])
    me.polygons.foreach_set('use_smooth',np.ones(len(me.polygons),bool))
    for side in 'RL':
        for j,w in enumerate(data[side+'weight'].T):
            attr=me.attributes.new('Chain'+side+str(j),'FLOAT','POINT')
            attr.data.foreach_set('value',w.astype('f'))
    me.update()
    ob=body.copy();ob.data=me
    bpy.context.scene.collection.objects.link(ob)
    ob.hide_set(False);ob.hide_render=False
    return ob

def arrays(me):
    w=np.empty((6,len(me.vertices)),'f')
    for i,row in enumerate(w):
        me.attributes['Chain'+'RL'[i//3]+str(i%3)].data.foreach_get('value',row)
    return w

def rig_for(parent,data):
    arm=bpy.data.armatures.new('Reach')
    ob=bpy.data.objects.new('Bilateral reach',arm)
    ob.parent=parent
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active=ob
    bpy.ops.object.mode_set(mode='EDIT')
    anchor=arm.edit_bones.new('Hold')
    anchor.tail=(0,0,1)
    for side in 'RL':
        a,b,c=map(Vector,data[side+'joints'])
        for i,(start,end) in enumerate([(a,b),(b,c),(c,c+Vector(data[side+'basis'][:,0]))]):
            bone=arm.edit_bones.new(side+str(i))
            bone.head=start;bone.tail=end
    bpy.ops.object.mode_set(mode='OBJECT')
    return ob

def bind(obj,rig,source=None):
    if source is None:w=arrays(obj.data)
    else:
        tree=KDTree(len(source.data.vertices))
        for i,v in enumerate(source.data.vertices):tree.insert(v.co,i)
        tree.balance()
        w=arrays(source.data)[:,[tree.find(v.co)[1] for v in obj.data.vertices]]
    if w.max()<.5:raise ValueError('Lost cage weights')
    for name,row in zip(['Hold']+[s+str(i) for s in 'RL' for i in range(3)],
                        [1-w.sum(0),*w]):
        g=obj.vertex_groups.new(name=name)
        bins=np.rint(row*255).astype(int)
        for value in np.unique(bins):
            if value>0:g.add(np.flatnonzero(bins==value).tolist(),min(1,value/255),'REPLACE')
    mod=obj.modifiers.new('Articulated reach','ARMATURE')
    mod.object=rig;mod.use_deform_preserve_volume=True
    return w

def pose(rig,data,side,frame,target,pole,orientation,*,origin=None,stretch=None):
    """Solve a wrist in rig space. A None frame poses without writing action keys."""
    a,b,c=map(Vector,data[side+'joints'])
    if origin is not None:
        shift=Vector(origin)-a
        a,b,c=(j+shift for j in (a,b,c))
    if stretch is not None:
        if len(stretch)!=2 or min(stretch)<=0:raise ValueError("Invalid link lengths")
        upper,lower=b-a,c-b
        b=a+upper*stretch[0]
        c=b+lower*stretch[1]
    hand=orientation@Matrix(data[side+'basis']).to_quaternion().inverted()
    q,r,_,error=reach(b-a,c-b,Vector(target)-a,pole,hand)
    if error>.01:raise ValueError((side,frame,error))
    elbow=a+q@(b-a)
    for i,(point,rotation) in enumerate([(a,q),(elbow,q@r),(Vector(target),hand)]):
        bone=rig.pose.bones[side+str(i)]
        rest=bone.bone.matrix_local
        local=rest.inverted()@Matrix.Translation(point)@rotation.to_matrix().to_4x4()@rest.to_3x3().to_4x4()
        rot=local.to_quaternion()
        rot.make_compatible(bone.rotation_quaternion)
        bone.rotation_quaternion=rot
        bone.location=local.translation
        if stretch is not None:
            # This rig is made of independent sockets aligned on local Y.
            bone.scale=(1.,stretch[i] if i<2 else 1.,1.)
            if frame is not None:bone.keyframe_insert("scale",frame=frame)
        if frame is not None:
            for key in ('rotation_quaternion','location'):bone.keyframe_insert(key,frame=frame)
    return elbow

def shells(ob,weights,material,lining,data,side):
    """Split plate islands by the dominant anatomical influence on the original cage."""
    import bmesh
    me=ob.data
    lo=len(me.materials)
    me.materials.append(lining)
    for f in me.polygons:
        if weights[list(f.vertices)].mean()>.4:f.material_index=lo
    src=data['rest']
    region=data[side+'weight']
    joints=data[side+'finger'].reshape(15,-1).T
    slots=np.c_[region[:,1],np.maximum(0,region[:,2]-joints.sum(1)),joints]
    active=slots.sum(1)
    faces=data['faces']
    sel=faces[(active[faces].mean(1)>.44)]
    mesh=bpy.data.meshes.new('Segmented shell')
    mapping={};points=[];polygons=[]
    for f in sel:
        slot=slots[f].mean(0).argmax()
        poly=[]
        for i in f:
            if (slot,i) not in mapping:
                mapping[slot,i]=len(points);points.append(src[i])
            poly.append(mapping[slot,i])
        polygons.append(poly)
    mesh.from_pydata(points,[],polygons)
    bm=bmesh.new();bm.from_mesh(mesh);bm.normal_update()
    for v in bm.verts:
        v.co+=v.normal*.032
        if v.is_boundary:
            inward=sum((f.calc_center_median()-v.co for f in v.link_faces),Vector())
            v.co+=inward.normalized()*.013
    bm.to_mesh(mesh);bm.free()
    mesh.materials.append(material)
    mesh.polygons.foreach_set('use_smooth',np.ones(len(polygons),bool))
    part=bpy.data.objects.new('Articulated inlays',mesh)
    bpy.context.scene.collection.objects.link(part)
    part.parent=ob.parent
    sub=part.modifiers.new('Cast','SUBSURF');sub.levels=2;sub.render_levels=2
    solid=part.modifiers.new('Gauge','SOLIDIFY');solid.thickness=.022
    edge=part.modifiers.new('Chamfer','BEVEL');edge.width=.006;edge.segments=2
    return part
