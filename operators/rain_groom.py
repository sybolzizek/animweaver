"""Deform uniformly sampled strand sets in local space; preserve root positions."""

import numpy as np


def rain_groom(paths, seed=1, wind=(0.32, 0.09, 0.06), radius=0.03, wet=0.44):
    x = np.asarray(paths, dtype=float).copy()
    if x.ndim != 3 or x.shape[2] != 3 or radius <= 0 or not 0 <= wet <= 1:
        raise ValueError("Expected N x samples x 3 and valid radius/wet fraction")
    n, k, _ = x.shape
    t = np.linspace(0, 1, k)[None, :, None]
    rng = np.random.default_rng(seed)
    # Cluster by trajectory, so nearby roots combed in opposite directions remain separate.
    ids = (
        np.floor(x[:, [k // 3, 2 * k // 3], :] / (radius * 3)).astype(int).reshape(n, 6)
    )
    _, idx = np.unique(ids, axis=0, return_inverse=True)
    idx = idx.ravel()
    centers = np.zeros((idx.max() + 1, k, 3))
    np.add.at(centers, idx, x)
    centers /= np.bincount(idx)[:, None, None]
    phase = rng.uniform(0, 6.28, (len(centers), 1, 1))[idx]
    x += wet * (centers[idx] - x) * (1 - np.exp(-t * 10)) * (1 - 0.58 * t**8)
    x += (
        np.array(wind)
        * t**3
        * (0.83 + 0.26 * np.sin(phase) + 0.1 * np.sin(phase + 7 * t))
    )
    x += (
        radius * np.sin(phase + 9 * t) * np.sin(t * 3.14) * np.array([0.54, 0.38, 0.44])
    )
    fly = rng.random((n, 1, 1)) < 0.024
    x += (
        rng.normal(size=(n, 1, 3))
        * radius
        * (0.08 + fly * 1.3)
        * np.sin(t * (5 + rng.random((n, 1, 1)) * 5))
        * t**0.45
    )
    return x.astype("f")


def layered_locks(guides, seed=1, groups=32, count=64, steps=24, width=.02, stagger=.13):
    """Cubic guide fan with coherent sublocks, staggered ends and stray fibers."""
    import numpy as np
    g = np.asarray(guides, float)
    if g.ndim != 3 or g.shape[1:] != (4, 3) or len(g)<2 or not 0<=stagger<1:
        raise ValueError('Expected two or more cubic guides and a fractional stagger')
    rng = np.random.default_rng(seed)
    result = []
    for j in range(groups):
        f = (j+rng.random())*(len(g)-1)/groups
        i = int(f)
        base = g[i]+(f-i)*(g[i+1]-g[i])
        base += rng.normal(size=(4,3))*width*np.array([.4,1,1,1.4])[:,None]
        q = base+rng.normal(size=(count,4,3))*width*np.array([.65,.8,.54,.24])[None,:,None]
        q[::12] += rng.normal(size=q[::12].shape)*width
        t = np.linspace(0,1,steps)[None,:,None]*(1-rng.uniform(0,stagger)-rng.normal(0,stagger*.28,(count,1,1)))
        p = sum(q[:,k:k+1]*v for k,v in enumerate(((1-t)**3,3*t*(1-t)**2,3*t*t*(1-t),t**3)))
        p += width*.07*rng.normal(size=p.shape)
        result.append(p)
    return np.concatenate(result)


def scalp_undercoat(mesh, center, radii, limit, material, collection, *, seed=52, count=32000, lift=.04):
    """Trace meridians on evaluated scalp, from crown to a supplied angular hairline.

    Z up, front -Y. Limit is a callable from azimuth to polar angle, in radians.
    """
    import bpy
    from mathutils.bvhtree import BVHTree
    from operators.portrait_relief import add_strands
    ev = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
    tree = BVHTree.FromPolygons([v.co for v in ev.data.vertices],
                               [tuple(p.vertices) for p in ev.data.polygons if p.material_index == 0])
    rng = np.random.default_rng(seed)
    center, radii = np.asarray(center), np.asarray(radii)
    rows = []
    for a in np.linspace(0, np.pi*2, 193):
        t = np.linspace(0,limit(a),64)
        rays = np.stack([np.sin(a)*np.sin(t), -np.cos(a)*np.sin(t), np.cos(t)],axis=1)*radii
        hits = [tree.ray_cast(center+ray*2, -ray)[0] for ray in rays]
        if any(h is None for h in hits):
            raise ValueError("Open scalp at azimuth %g" % a)
        rows.append(hits)
    rows = np.asarray(rows)
    u = rng.uniform(0,192,(count,1))
    t = np.linspace(0,1,15)[None,:]
    u = (u+np.sin(u*.23)*t*1.65+rng.normal(0,.15,(count,1))*t)%192
    v = np.minimum(62.999,rng.uniform(0,47,(count,1))+t*rng.uniform(13,23,(count,1)))
    i,j = u.astype(int),v.astype(int)
    a,c = (u-i)[...,None],(v-j)[...,None]
    p = (rows[i,j]*(1-a)+rows[i+1,j]*a)*(1-c)+(rows[i,j+1]*(1-a)+rows[i+1,j+1]*a)*c
    n = (p-center)/radii**2
    n /= np.linalg.norm(n,axis=-1,keepdims=True)
    p += n*(lift*(.14+np.sin(t*2.64))*rng.uniform(.52,1.28,(count,1))-.008)[...,None]
    p += rng.normal(0,lift*.025,p.shape)
    return add_strands("Undercoat",p,.035*lift*(1-.94*t**3),material,collection,mesh)


def comb_sections(paths, count, seed, width, radius, samples=32):
    """Sample a comb defined by root, ridge, break and tip sections in 3D."""
    import numpy as np
    rng = np.random.default_rng(seed)
    paths = np.asarray(paths, float)
    if paths.ndim != 3 or paths.shape[-1]!=3 or len(paths)<2 or paths.shape[1]<3:
        raise ValueError("Supply at least two guide paths with equal station counts")
    u = np.linspace(0,1,paths.shape[1])
    steps = np.linspace(0,1,samples)[None,:,None]
    out = []
    for i in range(len(paths)-1):
        f = rng.random((count,1,1))
        # Subgroups share a parting but do not terminate in a straight cut.
        tuft = np.floor(7*f)/7
        f = f*(1-.66*u[None,:,None])+(.065+tuft)*.66*u[None,:,None]
        p = paths[i]+(paths[i+1]-paths[i])*f
        delta = rng.normal(size=(7,len(u),3))*width
        p += delta[(tuft[:,0,0]*7).round().astype(int)]*.51
        p += rng.normal(size=p.shape)*width*(1-.7*u[None,:,None])
        p[::16] += rng.normal(size=p[::16].shape)*width*1.65
        vel = np.gradient(p,axis=1)
        t = steps*(len(u)-1)*np.clip(rng.normal(.979,.044,(count,1,1)),.79,1.076)
        j = np.minimum(t.astype(int),len(u)-2)
        v = t-j
        k = np.arange(count)[:,None,None]
        b = np.arange(3)
        q = p[k,j,b]*(1-3*v*v+2*v**3)+p[k,j+1,b]*(3*v*v-2*v**3)
        q += vel[k,j,b]*v*(1-v)**2-vel[k,j+1,b]*v*v*(1-v)
        out.append(q+rng.normal(size=q.shape)*width*.048)
    return np.concatenate(out),radius*(1-.976*steps[0,:,0]**2.3)


def settle_locks(paths, surface, clearance, samples=12):
    """Fit guide samples to the evaluated skin envelope, in skin-local coordinates."""
    from mathutils.bvhtree import BVHTree
    import bpy
    p = np.asarray(paths, float)
    if p.ndim!=3 or p.shape[2]!=3 or p.shape[1]<3 or samples<3:
        raise ValueError('Invalid strand dimensions')
    mesh = surface.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    tree = BVHTree.FromPolygons([v.co for v in mesh.vertices],
         [tuple(f.vertices) for f in mesh.polygons if f.material_index==0])
    j = np.unique(np.round(np.linspace(0,p.shape[1]-1,samples)).astype(int))
    anchors = p[:,j]
    limits = np.broadcast_to(clearance,p.shape[:2])[:,j]
    if np.min(limits)<=0:
        raise ValueError("Clearances must be positive")
    q = np.array([tree.find_nearest(v)[0] for v in anchors.reshape(-1,3)]).reshape(anchors.shape)
    diff = q-anchors
    gap = np.linalg.norm(diff,axis=-1)
    move = diff*np.maximum(0,1-limits/np.maximum(gap,1e-8))[...,None]
    for _ in range(3):
        move[:,1:-1] = .25*(move[:,:-2]+2*move[:,1:-1]+move[:,2:])
    k = np.arange(p.shape[1])
    i = np.clip(np.searchsorted(j,k)-1,0,len(j)-2)
    u = ((k-j[i])/(j[i+1]-j[i]))[None,:,None]
    return p+move[:,i]*(1-u)+move[:,i+1]*u


def shape_locks(paths, labels, *, spread, stagger=.1, gather=.52, seed=1, anchor=None):
    """Shape existing trajectories into tapered tufts. Return paths and source parameters.

    Labels come from a full-trajectory solve. Optional anchor is a per-point
    pin weight (e.g. a tie). Parameters allow interpolation of animated paths.
    """
    x=np.asarray(paths,float)
    labels=np.asarray(labels)
    if (x.ndim!=3 or x.shape[2]!=3 or min(x.shape[:2])<2 or labels.shape!=(len(x),)
        or not np.isfinite(x).all() or not 0<=stagger<1 or not 0<=gather<=1
        or not np.isfinite(spread) or spread<0):
        raise ValueError("Invalid lock paths or styling controls")
    _,ix=np.unique(labels,return_inverse=True)
    ix=ix.ravel()
    n,m,_=x.shape
    count=len(np.bincount(ix))
    centers=np.zeros((count,m,3))
    np.add.at(centers,ix,x)
    centers/=np.bincount(ix)[:,None,None]
    tangent=np.gradient(centers,axis=1)
    tangent/=np.maximum(1e-9,np.linalg.norm(tangent,axis=2,keepdims=True))
    rng=np.random.default_rng(seed)
    t=np.linspace(0,1,m)[None,:,None]
    u=rng.normal(size=(count,1,3))
    v=rng.normal(size=(count,1,3))
    shift=(u*(1-t)+v*t)*spread
    shift-=tangent*np.sum(shift*tangent,axis=2,keepdims=True)
    w=np.ones((n,m)) if anchor is None else 1-np.broadcast_to(anchor,(n,m))
    if not ((w>=0)&(w<=1)).all():
        raise ValueError("Pins must be in [0,1]")
    lift=shift[ix]*np.sin(np.pi*t)**.78
    delta=(centers[ix]-x)*gather*(1-np.exp(-6*t))
    sculpt=x+(lift+delta)*w[:,:,None]
    cut=stagger*(.84*rng.uniform(size=(count,1))[ix]+.16*rng.uniform(size=(n,1)))
    src=(t[0,:,0]-cut*t[0,:,0]**2*w)*(m-1)
    i=np.clip(src.astype(int),0,m-2)
    batch=np.arange(n)[:,None]
    q=sculpt[batch,i]+(sculpt[batch,i+1]-sculpt[batch,i])*(src-i)[...,None]
    return q,src
