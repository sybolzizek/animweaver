"""Reduced contact dynamics. SI units. These are not a full multibody solver."""
import numpy as np

def normal_impulse(velocity_a,velocity_b,normal,effective_masses,restitution=0.):
    """Signed impulse vectors on A and B. Normal points from A to B."""
    a,b,n=np.asarray([velocity_a,velocity_b,normal],float)
    m=np.asarray(effective_masses,float)
    if (a.shape!=(3,) or m.shape!=(2,) or not np.all(np.isfinite([a,b,n]))
        or not np.isfinite(m).all() or min(m)<=0 or np.linalg.norm(n)<1e-10 or not 0<=restitution<=1):
        raise ValueError("Invalid contact")
    n=n/np.linalg.norm(n)
    j=max(0.,(a-b)@n)*(1+restitution)/np.sum(1/m)
    return -j*n,j*n

def recoil(impulse,mass,seconds,decay):
    """Displacement for a critically damped response to a velocity jump."""
    if mass<=0 or decay<=0:raise ValueError("Positive mass and decay required")
    t=np.maximum(0.,np.asarray(seconds,float))
    return (t*np.exp(-decay*t))[...,None]*np.asarray(impulse,float)/mass

def distributed_pose(origin,rest_pivots,rotations):
    """Compose absolute segment orientations with continuous joint anchors."""
    p=np.asarray(rest_pivots,float);r=np.asarray(rotations,float)
    if p.shape!=(len(r),3) or r.shape!=(len(p),3,3) or not len(p):
        raise ValueError("One orientation per pivot required")
    v=np.einsum('nij,nj->ni',r[:-1],np.diff(p,axis=0))
    return np.asarray(origin,float)+np.vstack((np.zeros(3),np.cumsum(v,axis=0)))
