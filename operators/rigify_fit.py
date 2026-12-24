"""Landmark-driven Rigify basic human, split limb weights and FK baking (Blender)."""
import numpy as np

def basic_rig(spine, limbs):
    """Spine is eight points from pelvis to crown. Side keys L/R each contain
    arm (clavicle to palm), leg (hip to toe) and two heel markers, in metres.
    """
    import bpy,addon_utils
    from mathutils import Vector
    if 'rigify' not in bpy.context.preferences.addons:
        addon_utils.enable('rigify', default_set=True)
    bpy.ops.object.armature_basic_human_metarig_add()
    meta=bpy.context.object
    bpy.ops.object.mode_set(mode='EDIT')
    ed=meta.data.edit_bones
    def chain(names,pts):
        if len(pts)!=len(names)+1:raise ValueError("Landmark count mismatch")
        for name,a,b in zip(names,pts,pts[1:]):
            bone=ed[name]
            old=bone.vector.copy()
            if (Vector(a)-Vector(b)).length<1e-4:raise ValueError(name)
            z=bone.z_axis.copy()
            bone.head=a;bone.tail=b
            bone.align_roll(old.rotation_difference(bone.vector)@z)
    chain(['spine']+['spine.%03d'%i for i in range(1,7)],spine)
    for side,(arm,leg,heel) in limbs.items():
        names=lambda seq:[n+'.'+side for n in seq.split()]
        chain(names('shoulder upper_arm forearm hand'),arm)
        chain(names('thigh shin foot toe'),leg)
        chain(names('heel.02'),heel)
        chain(names('pelvis'),[spine[0],leg[0]])
        v=Vector(spine[3])+Vector((arm[1][0]*.43,-.02,0))
        chain(names('breast'),[v,v+Vector((0,-.099,-.025))])
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.pose.rigify_generate()
    rig=bpy.context.object
    if rig==meta or not rig.pose.bones.get('DEF-foot.L'):raise RuntimeError('Rigify generation failed')
    meta.hide_render=True;meta.hide_set(True)
    for side in limbs:
        for name in ('upper_arm_parent','thigh_parent'):
            pb=rig.pose.bones[name+'.'+side]
            pb['IK_FK']=1.;pb['IK_Stretch']=0.
    bpy.context.view_layer.update()
    return rig

def split_weights(points,a,b,halfwidth=.29):
    """Distal fraction for a Rigify two-segment DEF chain."""
    u=np.asarray(b)-a
    if u@u<1e-10 or halfwidth<=0:raise ValueError("Invalid segment")
    k=np.clip(.5+(((np.asarray(points)-a)@u)/(u@u)-.5)/(2*halfwidth),0,1)
    return k*k*(3-2*k)

def footwear_weights(points,ankle,ball,*,band=(-.045,.062),toe_width=.036,collar=None):
    """Partition into shank, hindfoot and forefoot. Sole stays off the shank.
    Z is up. The toe crease follows the horizontal foot axis.
    """
    p=np.asarray(points,float);a=np.asarray(ankle,float);b=np.asarray(ball,float)
    v=b[:2]-a[:2];span=np.linalg.norm(v)
    if not span or band[1]<=band[0] or toe_width<=0:raise ValueError('Foot landmarks')
    def smooth(t):
        t=np.clip(t,0,1);return t*t*(3-2*t)
    u=((p[:,:2]-a[:2])@v)/span
    toe=smooth(.5+(u-span)/(2*toe_width))
    shaft=smooth((p[:,2]-a[2]-band[0])/(band[1]-band[0]))*(1-smooth((u-.28*span)/(.58*span)))
    if collar is not None:
        start,stop=collar
        if not 0<=start<stop:raise ValueError("Collar heights must increase above ankle")
        # A tall tongue may lie over the ball of the foot in plan view.
        gate=smooth((p[:,2]-a[2]-start)/(stop-start))
        shaft+=gate*(1-shaft)
    return np.stack((shaft,(1-shaft)*(1-toe),(1-shaft)*toe),1)

def world_fk(rig, rotations, frame, previous, translations=None):
    """Apply world-space rest deltas to one dependency level of FK controls."""
    import bpy
    from mathutils import Matrix,Vector
    for name,R in rotations.items():
        pb=rig.pose.bones[name]
        dest=Matrix(R).to_4x4()@pb.bone.matrix_local
        dest.translation=pb.head if translations is None or name not in translations else pb.bone.head_local+Vector(translations[name])
        local=rig.convert_space(pose_bone=pb,matrix=dest,from_space='POSE',to_space='LOCAL')
        q=local.to_quaternion()
        if name in previous and q.dot(previous[name])<0:q.negate()
        previous[name]=q.copy()
        pb.rotation_mode='QUATERNION';pb.rotation_quaternion=q
        pb.keyframe_insert('rotation_quaternion',frame=frame)
        if translations is not None and name in translations:
            pb.location=local.translation;pb.keyframe_insert('location',frame=frame)
    bpy.context.view_layer.update()

def surface_skin(surface,weights,targets,*,samples=10,bandwidth=.025):
    """Blender-native smooth support transfer for a preselected anatomical patch.
    Supply rest-space points in the same frame and crop unrelated layers first.
    """
    from mathutils.kdtree import KDTree
    src=np.asarray(surface,float);dst=np.asarray(targets,float)
    fields=np.stack(list(weights.values()),axis=1)
    if (src.ndim!=2 or dst.ndim!=2 or src.shape[1:]!=(3,) or dst.shape[1:]!=(3,)
        or len(src)!=len(fields) or not len(src) or samples<1 or bandwidth<=0
        or not all(np.isfinite(x).all() for x in (src,dst,fields,bandwidth))
        or np.any(fields<0) or np.any(fields.sum(axis=1)<=0)):
        raise ValueError('Invalid source patch')
    tree=KDTree(len(src))
    for i,p in enumerate(src):tree.insert(p,i)
    tree.balance()
    n=min(samples,len(src))
    ids=np.empty((len(dst),n),int);r=np.empty_like(ids,float)
    for j,p in enumerate(dst):
        for k,(_,i,d) in enumerate(tree.find_n(p,n)):
            ids[j,k]=i;r[j,k]=d
    # Remove the common stand-off before smoothing (e.g. a thick jacket).
    d2=r*r
    basis=np.exp(-(d2-d2.min(axis=1,keepdims=True))/(bandwidth**2))
    basis/=basis.sum(axis=1,keepdims=True)
    fields=fields/fields.sum(axis=1,keepdims=True)
    out={}
    for key,row in zip(weights,fields.T):
        if row.any():out[key]=np.sum(basis*row[ids],axis=1)
    return out

def layered_skin(obj,rig,linear_fraction):
    """Apply local linear skinning over a dual-quaternion armature in Blender.
    Both modifiers consume the same undeformed cage. Keep this before smoothing.
    """
    w=np.asarray(linear_fraction,float)
    if w.shape!=(len(obj.data.vertices),) or not np.all((w>=0)&(w<=1)):
        raise ValueError("Expected one bounded blend weight per vertex")
    mods=obj.modifiers
    base=next((i for i,m in enumerate(mods) if m.type=='ARMATURE' and m.object==rig),None)
    if base is None or not mods[base].use_deform_preserve_volume:
        raise ValueError("Requires a preserve-volume armature")
    mask=obj.vertex_groups.new(name='Linear influence')
    values=np.rint(w*64)
    for k in np.unique(values):
        if k>0:mask.add(np.flatnonzero(values==k).tolist(),float(k/64),'REPLACE')
    m=mods.new('Regional linear blend','ARMATURE')
    m.object=rig;m.vertex_group=mask.name;m.use_multi_modifier=True
    m.use_deform_preserve_volume=False
    mods.move(len(mods)-1,base+1)
    return m


def rebind_footwear(obj,rig,indices,side,*,collar,band=(-.045,.062),toe_width=.012):
    """Replace deformation groups only on selected boot vertices of a Rigify rig.
    Supply ankle-relative collar heights. Preserve non-bone masks and other vertices.
    """
    ids=np.asarray(indices)
    if ids.ndim!=1 or ids.dtype.kind not in 'iu':raise ValueError('Expected integer vertex indices')
    ids=np.unique(ids)
    if not len(ids) or ids.min()<0 or ids.max()>=len(obj.data.vertices):raise ValueError('Boot indices')
    bones=rig.data.bones
    foot=bones['DEF-foot.'+side]
    a=np.array(foot.head_local)
    p=np.empty(len(obj.data.vertices)*3,'f')
    obj.data.vertices.foreach_get('co',p)
    M=np.array(rig.matrix_world.inverted()@obj.matrix_world)
    points=p.reshape(-1,3)[ids]@M[:3,:3].T+M[:3,3]
    shaft,heel,toe=footwear_weights(points,a,foot.tail_local,band=band,collar=collar,toe_width=toe_width).T
    split=split_weights(points,np.array(bones['DEF-shin.'+side].head_local),a)
    fields=np.stack((shaft*(1-split),shaft*split,heel,toe),axis=1)
    # Quantize a partition via rounded cumulative boundaries to keep total exactly one.
    units=np.diff(np.rint(np.cumsum(fields,axis=1)*128),axis=1,prepend=0)
    if not np.all(units.sum(1)==128):raise ValueError('Nonconservative weights')
    selection=ids.tolist()
    for g in obj.vertex_groups:
        if g.name in bones and bones[g.name].use_deform:g.remove(selection)
    for name,row in zip(('shin.'+side,'shin.'+side+'.001','foot.'+side,'toe.'+side),units.T):
        key='DEF-'+name
        group=obj.vertex_groups.get(key) or obj.vertex_groups.new(name=key)
        for level in np.unique(row):
            if level:group.add(ids[row==level].tolist(),float(level)/128,'REPLACE')

