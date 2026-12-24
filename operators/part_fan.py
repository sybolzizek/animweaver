"""Grow parting sections from a measured scalp line and two comb directions."""
import numpy as np
from .rain_groom import comb_sections

def grow_part(surface, line, direction, *, lift, length, density, thickness, seed=1):
    """Project section stations to skin, lift along surface normals, rebind roots.

    Line and direction are corresponding (n,3) arrays in head coordinates.
    density denotes hairs between consecutive stations along the part.
    """
    p=np.asarray(line,float)
    d=np.asarray(direction,float)
    if p.ndim!=2 or p.shape!=d.shape or p.shape[1]!=3 or len(p)<2 or not np.isfinite([p,d]).all():
        raise ValueError("Expected matched line and direction arrays")
    norm=np.linalg.norm(d,axis=1,keepdims=True)
    if np.min(norm)<1.e-8 or min(lift,length,density,thickness)<=0:
        raise ValueError("Invalid fan scale or direction")
    root=surface.bind(p)
    a=surface.sample(root,surface.p)
    n=surface.sample(root,surface.n)
    n/=np.maximum(1e-8,np.linalg.norm(n,axis=1,keepdims=True))
    t=np.linspace(0,1,10)[None,:,None]
    v=d/norm
    probe=a[:,None]+length*(v[:,None]*np.sin(1.63*t)-n[:,None]*(1-np.cos(1.63*t)))
    binding=surface.bind(probe.reshape(-1,3))
    origin=surface.sample(binding,surface.p).reshape(probe.shape)
    normal=surface.sample(binding,surface.n).reshape(probe.shape)
    normal/=np.maximum(1e-8,np.linalg.norm(normal,axis=2,keepdims=True))
    envelope=(1-np.exp(-13*t))*(1-.69*t**1.7)
    q=origin+normal*lift*envelope
    paths,radii=comb_sections(q,density,seed,lift*.119,thickness,samples=36)
    return surface.rebind(paths,fade=.17,clearance=-thickness)[0],radii
