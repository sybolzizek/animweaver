"""Non-destructive density grading and peripheral fibers on native Curves."""
import numpy as np
from operators.portrait_relief import add_strands


def read_uniform(obj):
    h=obj.data
    n=len(h.curves)
    if n==0 or len(h.points)%n:raise ValueError('Require uniform nonempty strands')
    offsets=np.empty(n+1,'i')
    h.curve_offset_data.foreach_get('value',offsets)
    if np.ptp(np.diff(offsets)):raise ValueError('Variable length curves')
    p=np.empty((len(h.points),3),'f')
    r=np.empty(len(h.points),'f')
    h.attributes['position'].data.foreach_get('vector',p.ravel())
    h.attributes['radius'].data.foreach_get('value',r)
    return p.reshape(n,-1,3),r.reshape(n,-1)


def thin(obj,keep,scale,seed=1):
    """Grade density in place while preserving each surviving follicle."""
    p,r=read_uniform(obj)
    rng=np.random.default_rng(seed)
    visible=rng.random(len(r))<np.clip(keep(p[:,0]),0,1)
    r*=visible[:,None]*np.clip(scale(p[:,0]),.0,2.)[:,None]
    obj.data.attributes['radius'].data.foreach_set('value',r.ravel())
    obj.data.update_tag()


def wisps(obj,center,collection,count=1500,seed=18):
    """Grow short broken filaments along the outer radial envelope.
    Preserve the source rest roots and stop above hanging contact zones.
    """
    p,r=read_uniform(obj)
    rng=np.random.default_rng(seed)
    ii=rng.choice(len(p),size=count,replace=False)
    t=np.linspace(0,1,p.shape[1])[None,:]
    u=t*rng.uniform(.23,.63,(count,1))*(p.shape[1]-1)
    i=u.astype(int)
    base=p[ii[:,None],i]*(1-u+i)[...,None]+p[ii[:,None],i+1]*(u-i)[...,None]
    n=base-center
    n/=np.maximum(1e-7,np.linalg.norm(n,axis=-1,keepdims=True))
    curl=np.cross(n,np.gradient(base,axis=1))
    curl/=np.maximum(1e-7,np.linalg.norm(curl,axis=-1,keepdims=True))
    bulge=np.sin(t*2.76)*rng.gamma(2,.021,(count,1))
    drift=t*np.sin(t*rng.uniform(5,12,(count,1)))*rng.normal(0,.033,(count,1))
    q=base+n*bulge[...,None]+curl*drift[...,None]
    return add_strands('Peripheral hairs',q,r[ii]*.76,obj.data.materials[0],collection)

