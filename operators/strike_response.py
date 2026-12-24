"""Retime baked FK by beats and split the upper body's follow-through from contacts."""
import numpy as np
from .soft_motion import smooth, lag


def clock(samples, marks):
    """Monotone cubic through display/source beat pairs. Immutable sync at marks."""
    x,y = np.asarray(marks,float).T
    t = np.asarray(samples,float)
    if (len(x)<2 or not np.isfinite([x,y]).all() or np.any(np.diff(x)<=0)
            or np.any(np.diff(y)<=0) or t.min()<x[0] or t.max()>x[-1]):
        raise ValueError('Ordered beats must cover exposure times')
    d=np.diff(y)/np.diff(x)
    v=np.r_[d[0],2*d[:-1]*d[1:]/(d[:-1]+d[1:]),d[-1]]
    i=np.clip(np.searchsorted(x,t)-1,0,len(x)-2)
    h=x[i+1]-x[i]
    k=(t-x[i])/h
    return (1-k)**2*((1+2*k)*y[i]+h*k*v[i])+k*k*((3-2*k)*y[i+1]-(1-k)*h*v[i+1])


def angular_echo(track, energy, *, gain, limit, fps=24):
    """A damped angular residual on a hemisphere-continuous quaternion track."""
    from mathutils import Quaternion
    q=np.asarray(track,float).copy()
    if q.ndim!=2 or q.shape[1]!=4 or len(q)!=len(energy) or not np.isfinite(q).all():
        raise ValueError('Expected a quaternion for each sample')
    n=np.linalg.norm(q,axis=1,keepdims=True)
    if n.min()<1e-7: raise ValueError('Degenerate rotation')
    q/=n
    for j in range(1,len(q)):
        if q[j]@q[j-1]<0:q[j]*=-1
    slow=lag(q,frequency=3.4,damping=.48,fps=fps)
    out=[]
    for src,dst,e in zip(q,slow,energy):
        a,b=Quaternion(src),Quaternion(dst).normalized()
        off=a.rotation_difference(b)
        if off.w<0:off.negate()
        delta=limit*np.tanh(off.angle*gain/limit)*e
        r=a@Quaternion(off.axis,delta)
        r.make_compatible(a)
        out.append(r[:])
    return np.asarray(out)


def accent(rig, marks, controls, *, holds=(),fps=24):
    """controls = control name -> (follow gain, max radians). Requires dense FK bake.

    Copy the action, never touch the donor. Only retime pose controls, excluding
    unrelated camera/prop curves. Choose holds to pin contact and release frames.
    """
    src=rig.animation_data.action
    if len(src.slots)!=1: raise ValueError("Use a single-slot FK action")
    frames=np.arange(marks[0][0],marks[-1][0]+1)
    times=clock(frames,marks)
    amp=smooth(0,4,np.minimum(frames-frames[0],frames[-1]-frames))
    for f in holds:amp*=smooth(.45,3.45,np.abs(frames-f))
    dst=src.copy()
    dst.name=rig.name+" • follow through"
    curves=dst.layers[0].strips[0].channelbags[0].fcurves
    tracks={}
    for c in curves:
        if not c.data_path.startswith('pose.bones[') or len(c.keyframe_points)<2:continue
        tracks.setdefault(c.data_path,{})[c.array_index]=(c,np.array([c.evaluate(float(t)) for t in times]))
    for name,(gain,limit) in controls.items():
        p=rig.pose.bones[name].path_from_id('rotation_quaternion')
        if p not in tracks or len(tracks[p])!=4:continue
        q=np.array([tracks[p][i][1] for i in range(4)]).T
        out=angular_echo(q,amp,gain=gain,limit=limit,fps=fps)
        for i in range(4): tracks[p][i][1][:]=out[:,i]
    for data in tracks.values():
        for c,x in data.values():
            for f,v in zip(frames,x):
                pt=c.keyframe_points.insert(float(f),float(v),options={'FAST'})
                pt.interpolation='LINEAR'
            c.update()
    rig.animation_data.action=dst
    rig.animation_data.action_slot=dst.slots[0]
    return len(tracks)


def seat(scene,rig,bone,prop,shaft,end,carrier, *, lock,release=None):
    """Fit a hanging prop into a sewn carrier by its major axis, release to captured motion."""
    import bpy
    from mathutils import Matrix,Vector
    from .wardrobe_balance import transform
    from .dressed_detail import array
    scene.frame_set(lock)
    def axis():
        return rig.matrix_world@rig.pose.bones[bone].matrix
    def center(o):
        return o.matrix_world@(sum((Vector(p) for p in o.bound_box),Vector())/8)
    ob=carrier.evaluated_get(bpy.context.evaluated_depsgraph_get())
    cloud=transform(axis().inverted()@ob.matrix_world,array(ob.data.vertices,'co'))
    slot=np.median(cloud,0)
    slot[1]=np.percentile(cloud[:,1],4)
    direction=axis().to_3x3().col[1].normalized()
    source=(center(end)-center(shaft)).normalized()
    q=source.rotation_difference(direction)
    fit=Matrix.Translation(axis()@Vector(slot))@q.to_matrix().to_4x4()@Matrix.Translation(-center(shaft))
    local=axis().inverted()@fit@prop.matrix_world
    if release is None:
        if prop.parent!=rig or prop.parent_bone!=bone:raise ValueError('Unbound carrier')
        prop.matrix_world=axis()@local
        return
    a,z=release
    poses=[]
    for f in range(lock,z+1):
        scene.frame_set(f)
        poses.append((axis()@local).lerp(prop.matrix_world,float(smooth(a,z,f))))
    prev=None
    for f,m in enumerate(poses,lock):
        scene.frame_set(f)
        prop.matrix_world=m
        if prop.rotation_mode=='QUATERNION':
            q=prop.rotation_quaternion.copy()
            if prev is not None:q.make_compatible(prev)
            prop.rotation_quaternion=q
            prev=q
        for field in ('location','rotation_quaternion' if prop.rotation_mode=='QUATERNION' else 'rotation_euler'):
            prop.keyframe_insert(field,frame=f)

