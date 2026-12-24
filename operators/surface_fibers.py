"""Grow short fibers from image-weighted triangular surfaces in Blender."""
import numpy as np


def grow(surface, evaluate, count, *, seed=0, samples=9, radius=.001, field=None):
    """evaluate(points,normals) returns density, lengths and comb direction.
    Densities are sampled per triangle, roots are weighted by surface area.
    """
    rng=np.random.default_rng(seed)
    tri=surface.p[surface.f]
    cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    def norm(a):return a/np.maximum(1.e-9,np.linalg.norm(a,axis=-1,keepdims=True))
    normals=norm(cross)
    if field is None:
        density,_,_=evaluate(tri.mean(1),normals)
    else:
        field=np.asarray(field)
        if field.ndim!=2 or len(field)!=len(surface.p):
            raise ValueError('Expected per-vertex fiber evidence')
        density,_,_=evaluate(tri.mean(1),normals,field[surface.f].mean(1))
    w=np.maximum(density,0)*np.linalg.norm(cross,axis=-1)
    if not np.isfinite(w).all() or w.sum()<=0:raise ValueError('Empty fiber mask')
    ids=rng.choice(len(tri),size=count,p=w/w.sum())
    bary=rng.dirichlet([1,1,1],size=count)
    roots=np.einsum('nij,ni->nj',tri[ids],bary)
    n=normals[ids]
    extra=[] if field is None else [np.einsum('ijk,ij->ik',field[surface.f[ids]],bary)]
    _,length,direction=evaluate(roots,n,*extra)
    length=length*rng.uniform(.43,1.33,count)
    tangent=norm(direction-(direction*n).sum(1,keepdims=True)*n+rng.normal(0,.2,n.shape))
    u=np.linspace(0,1,samples)[None,:,None]
    side=np.cross(tangent,n)
    wave=np.sin(u*6+rng.uniform(0,6.28,(count,1,1)))*u*.105
    paths=roots[:,None]-n[:,None]*radius+length[:,None,None]*(
        u*tangent[:,None]+(.55*u-.24*u*u)*n[:,None]+wave*side[:,None])
    r=radius*rng.uniform(.64,1.25,(count,1))*(1-.94*u[0,:,0]**1.55)
    return paths,r

