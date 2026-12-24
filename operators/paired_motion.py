"""World-space effector coupling, support limits and retimed flight in metres."""
import numpy as np

def shared_anchor(target, origins, reaches, offsets, *, passes=32):
    """Find a reachable shared marker. Effector i sits at marker + offsets[i].
    Returns marker and residual overreach for each chain, including infeasible poses.
    """
    c=np.asarray(origins,float)-np.asarray(offsets,float)
    r=np.asarray(reaches,float)
    p=np.array(target,float)
    if c.shape!=(len(r),3) or p.shape!=(3,) or not len(r) or np.any(r<=0) or not all(np.isfinite(v).all() for v in (c,p,r)):
        raise ValueError('Expected finite 3D reach spheres')
    if len(r)==2:
        axis=c[1]-c[0]
        separation=np.linalg.norm(axis)
        if separation>sum(r):
            p=c[0]+axis*((r[0]+(separation-sum(r))/2)/separation)
            return p,np.full(2,(separation-sum(r))/2)
    for _ in range(passes):
        d=p-c
        residual=d*(1-r/np.maximum(np.linalg.norm(d,axis=1),1e-12)).clip(min=0)[:,None]
        if np.max(abs(residual))<1e-7:break
        active=np.linalg.norm(residual,axis=1)>0
        p-=residual[active].mean(axis=0)
    return p,np.maximum(0,np.linalg.norm(p-c,axis=1)-r)

def plant_height(root, hip_offsets, ankles, lengths):
    """Upper root-height limit for prescribed horizontal travel over planted feet."""
    d=np.asarray(ankles,float)-np.asarray(hip_offsets,float)
    span=np.square(lengths)-np.sum((d[:,:2]-np.asarray(root)[:2])**2,axis=1)
    if np.any(span<0):raise ValueError('Step or shorten horizontal travel')
    return min(root[2],np.min(d[:,2]+np.sqrt(span)))

def flight(z0,z1,phase,seconds,gravity=9.81):
    if seconds<=0 or not 0<=phase<=1:raise ValueError('Invalid flight interval')
    return (1-phase)*z0+phase*z1+.5*gravity*seconds**2*phase*(1-phase)
