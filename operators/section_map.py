"""Smooth coordinate transfer between corresponding height and width measurements."""
import numpy as np

def section_values(heights, measurements):
    """Rows are ascending source height, then target fields. Flat outside the table."""
    table=np.asarray(measurements,float)
    if table.ndim!=2 or min(table.shape)<2 or not np.isfinite(table).all() or np.any(np.diff(table[:,0])<=0):
        raise ValueError("Expected ordered noncoincident stations")
    x=table[:,0]
    y=table[:,1:]
    dx=np.diff(x)[:,None]
    slopes=np.diff(y,axis=0)/dx
    lo,hi=slopes[:-1],slopes[1:]
    mid=np.zeros_like(lo)
    np.divide(2*lo*hi,lo+hi,out=mid,where=lo*hi>0)
    m=np.vstack([slopes[:1],mid,slopes[-1:]])
    v=np.asarray(heights,float)
    i=np.clip(np.searchsorted(x,v)-1,0,len(x)-2)
    u=np.clip((v-x[i])[...,None]/dx[i],0,1)
    return y[i]+(y[i+1]-y[i])*u*u*(3-2*u)+dx[i]*u*(1-u)*((1-u)*m[i]-u*m[i+1])


def relax_paths(points, strength, *, passes=4):
    """Smooth along each strand with a per-sample mask. Retain roots and tips."""
    p=np.array(points,float,copy=True)
    if p.ndim!=3 or p.shape[-1]!=3 or p.shape[1]<3 or passes<0:
        raise ValueError("Expected paths of at least three points")
    w=np.broadcast_to(strength,p.shape[:2])
    if not np.all((w>=0)&(w<=1)):
        raise ValueError("Weights must be within [0,1]")
    for _ in range(passes):
        p[:,1:-1]+=w[:,1:-1,None]*(.5*(p[:,:-2]+p[:,2:])-p[:,1:-1])
    return p


def region_weights(obj, evaluated, prefixes, *, full=.85, floor=.1):
    """Read a smooth region mask from evaluated deform groups before baking."""
    if not 0<=floor<full<=1:
        raise ValueError("Invalid region thresholds")
    ids={g.index for g in obj.vertex_groups if g.name.startswith(tuple(prefixes))}
    if not ids:
        raise ValueError("No matching vertex groups")
    values=np.fromiter((sum(g.weight for g in v.groups if g.group in ids)
                        for v in evaluated.data.vertices),float)
    t=np.clip((values-floor)/(full-floor),0,1)
    return t*t*(3-2*t)
