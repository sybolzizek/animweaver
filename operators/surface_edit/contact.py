"""Bounded contact correction for a soft surface against an oriented shell."""
import numpy as np


def shell_contact(points, nearest, normals, weight, *, clearance=.06, softness=.18,
                  max_push=1.6):
    """Distance units follow the input mesh. Normals must face outward."""
    p,q,n = (np.asarray(a,float) for a in (points,nearest,normals))
    w = np.broadcast_to(np.asarray(weight,float),(len(p),))
    if (p.ndim != 2 or p.shape[1]!=3 or q.shape!=p.shape or n.shape!=p.shape
            or not all(np.isfinite(a).all() for a in (p,q,n,w))
            or not np.isfinite([clearance,softness,max_push]).all()
            or softness<=0 or max_push<=0 or ((w<0)|(w>1)).any()):
        raise ValueError('invalid shell contact input')
    length=np.linalg.norm(n,axis=1)
    if (length<1e-9).any():
        raise ValueError('degenerate shell normal')
    n=n/length[:,None]
    gap=((p-q)*n).sum(1)
    push=softness*np.logaddexp(0,(clearance-gap)/softness)
    return n*(np.minimum(push,max_push)*w)[:,None],gap
