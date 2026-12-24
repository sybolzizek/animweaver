"""Extend fitted hair past the tips without rescaling the original root arcs."""
import numpy as np


def continue_paths(paths, stations, *, steps=6, tangent_samples=5):
    """Cubic continuation through per-strand waypoints in the same coordinates.

    Keep every original sample. Use a short secant at the join to suppress
    strand-scale noise, limit tangent length to the adjacent chords.
    """
    x = np.asarray(paths, float)
    goal = np.asarray(stations, float)
    if (x.ndim != 3 or x.shape[-1]!=3 or x.shape[1]<2 or goal.ndim!=3
            or goal.shape[0]!=len(x) or goal.shape[2]!=3 or not goal.shape[1]
            or not np.isfinite(x).all() or not np.isfinite(goal).all()
            or steps<1 or tangent_samples<1):
        raise ValueError("Invalid path or station dimensions")
    knots=np.concatenate([x[:,-1:],goal],axis=1)
    delta=np.diff(knots,axis=1)
    def unit(v):
        return v/np.maximum(1.e-10,np.linalg.norm(v,axis=-1,keepdims=True))
    incoming=unit(x[:,-1:]-x[:,[-min(x.shape[1],tangent_samples+1)]])
    vec=unit(delta)
    mid=unit(vec[:,:-1]+vec[:,1:])
    tangent=np.concatenate([incoming,mid,vec[:,-1:]],axis=1)
    length=np.linalg.norm(delta,axis=-1,keepdims=True)
    t=np.linspace(0,1,steps+1)[None,1:,None]
    result=[x]
    for j,d in enumerate(np.split(delta,len(delta[0]),axis=1)):
        a=length[:,j:j+1]
        result.append(knots[:,j:j+1]+d*(3-2*t)*t*t+a*(
            tangent[:,j:j+1]*t*(1-t)**2-tangent[:,j+1:j+2]*t*t*(1-t)))
    return np.concatenate(result,axis=1)
