"""Array operators for authoring free forms, in caller units and axes."""
import math
import numpy as np

def unit(x):
    x=np.asarray(x,float)
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    if np.any(n<1e-10) or not np.isfinite(n).all():
        raise ValueError("Undefined direction")
    return x/n

class Cage:
    """Bernstein displacement lattice. Coordinates outside the box inherit edge offsets."""
    def __init__(self,lo,hi,shape=(4,4,4)):
        self.lo=np.asarray(lo,float)
        self.size=np.asarray(hi,float)-self.lo
        if (self.size<=0).any() or len(shape)!=3 or min(shape)<2:
            raise ValueError("Invalid cage")
        self.delta=np.zeros((*shape,3))

    def weights(self,p):
        t=np.clip((np.asarray(p).reshape(-1,3)-self.lo)/self.size,0,1)
        def basis(x,n):
            return np.stack([math.comb(n,i)*x**i*(1-x)**(n-i) for i in range(n+1)],1)
        b=[basis(x,n-1) for x,n in zip(t.T,self.delta.shape)]
        return np.einsum('ni,nj,nk->nijk',*b).reshape(len(t),-1)

    def __call__(self,p):
        p=np.asarray(p,float)
        return p+(self.weights(p)@self.delta.reshape(-1,3)).reshape(p.shape)

    def fit(self,p,target,ridge=.001):
        """Least squares with a prior on the current control positions."""
        w=self.weights(p)
        if ridge<=0:raise ValueError('Expected positive regularization')
        err=(np.asarray(target)-self(p)).reshape(-1,3)
        self.delta.reshape(-1,3)[:]+=np.linalg.solve(w.T@w+ridge*np.eye(w.shape[1]),w.T@err)
        return self

def path(knots,n=48):
    """Cubic Hermite interpolation on chord length."""
    p=np.asarray(knots,float)
    lengths=np.linalg.norm(np.diff(p,axis=0),axis=1)
    if n<2 or not len(lengths) or min(lengths)<1e-8:raise ValueError('Degenerate path')
    s=np.r_[0,lengths.cumsum()]
    m=np.gradient(p,s,axis=0)
    x=np.linspace(0,s[-1],n)
    i=np.searchsorted(s[1:-1],x)
    h=lengths[i,None]
    t=(x-s[i])[:,None]/h
    return p[i]+(p[i+1]-p[i])*t*t*(3-2*t)+h*t*(1-t)*((1-t)*m[i]-t*m[i+1])

def frame(points,axis=None,twist=0):
    """Parallel transport along an open polyline, twist in radians."""
    t=unit(np.gradient(points,axis=0))
    if axis is None:axis=np.eye(3)[abs(t[0]).argmin()]
    u=[unit(axis-t[0]*np.dot(t[0],axis))]
    for a,b in zip(t,t[1:]):
        k=1+a@b
        if k<1e-8:raise ValueError('Split path at reversal')
        u.append(unit(u[-1]-(u[-1]@b)*(a+b)/k))
    theta=np.broadcast_to(twist,len(t))[:,None]
    v=np.cross(t,u)
    return np.asarray(u)*np.cos(theta)+v*np.sin(theta),v*np.cos(theta)-u*np.sin(theta)

def loft(rings,cap=False):
    a=np.asarray(rings,float)
    n,k,_=a.shape
    if n<2 or k<3 or not np.isfinite(a).all():raise ValueError('Invalid rings')
    faces=[]
    for i in range(n-1):
        for j in range(k):
            p=i*k+j;q=i*k+(j+1)%k
            faces.append((p,q,q+k,p+k))
    if cap:faces.extend([tuple(reversed(range(k))),tuple(range((n-1)*k,n*k))])
    return a.reshape(-1,3),faces

def sweep(p,width,depth,axis=None,twist=0,section=None,cap=True):
    p=np.asarray(p,float)
    u,v=frame(p,axis,twist)
    if section is None:
        a=np.arange(12)*np.pi/6
        section=np.c_[np.cos(a),np.sin(a)]
    x,y=np.asarray(section).T
    def offset(b,r,f):
        return b[:,None,:]*np.broadcast_to(r,len(p))[:,None,None]*f[None,:,None]
    return loft(p[:,None,:]+offset(u,width,x)+offset(v,depth,y),cap)

def sphere(center,radius):
    return lambda p:np.linalg.norm(p-center,axis=-1)-radius

def project(p,sdf,gap=0,iterations=6,eps=1e-5):
    """Push samples outside a signed field. Return residual violations explicitly."""
    q=np.array(p,float)
    for _ in range(iterations):
        delta=np.maximum(gap-sdf(q),0)
        if delta.max()<eps:break
        grad=np.stack([(sdf(q+d)-sdf(q-d))/(2*eps) for d in eps*np.eye(3)],-1)
        q+=grad*(delta/np.maximum(1e-12,(grad**2).sum(-1)))[...,None]
    return q,np.maximum(gap-sdf(q),0)

def attach(points,start,end):
    """Move endpoints onto supplied surface anchors with zero end-slope correction."""
    p=np.asarray(points,float)
    t=np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()
    if not len(t) or t[-1]<=0:raise ValueError("Zero length")
    t=np.r_[0,t/t[-1]][:,None]
    w=t*t*(3-2*t)
    return p+(start-p[0])*(1-w)+(end-p[-1])*w


def sheet(grid):
    """Open quad patch with normalized per-vertex UVs, first grid axis is U."""
    p=np.asarray(grid,float)
    if p.ndim!=3 or p.shape[-1]!=3 or min(p.shape[:2])<2 or not np.isfinite(p).all():
        raise ValueError("expected finite M x N x 3 grid, M,N >= 2")
    m,n=p.shape[:2]
    start=np.arange(m*n).reshape(m,n)[:-1,:-1].ravel()
    faces=start[:,None]+[0,n,n+1,1]
    uv=np.stack(np.meshgrid(np.linspace(0,1,m),np.linspace(0,1,n),indexing="ij"),-1)
    return p.reshape(-1,3),faces,uv.reshape(-1,2)


def profile(knots, coordinates):
    """Shape-preserving cubic interpolation of section attributes. Clamp outside range."""
    a = np.asarray(knots, float)
    if a.ndim != 2 or len(a)<2 or a.shape[1]<2 or not np.isfinite(a).all():
        raise ValueError("Expected coordinate and attributes per row")
    x,y=a[:,0],a[:,1:]
    h=np.diff(x)[:,None]
    if np.any(h<=0):
        raise ValueError("Coordinates must increase")
    d=np.diff(y,axis=0)/h
    m=np.zeros_like(y)
    m[0],m[-1]=d[0],d[-1]
    u,v=d[:-1],d[1:]
    w=2*h[1:]+h[:-1]
    z=h[1:]+2*h[:-1]
    np.divide((w+z)*u*v,w*v+z*u,out=m[1:-1],where=u*v>0)
    q=np.clip(coordinates,x[0],x[-1])
    i=np.clip(np.searchsorted(x,q)-1,0,len(x)-2)
    t=((q-x[i])/(x[i+1]-x[i]))[...,None]
    return y[i]+(y[i+1]-y[i])*t*t*(3-2*t)+h[i]*t*(1-t)*((1-t)*m[i]-t*m[i+1])


def offset_sheet(grid, distance):
    """Displace an oriented regular grid along its local unit normals."""
    p = np.asarray(grid, float)
    if p.ndim != 3 or p.shape[-1]!=3 or min(p.shape[:2])<2:
        raise ValueError('Expected an M x N x 3 grid')
    du,dv = np.gradient(p,axis=(0,1))
    normal=unit(np.cross(du,dv))
    return p+np.broadcast_to(distance,p.shape[:2])[...,None]*normal


def sample_sheet(grid, uv):
    """Bilinear surface lookup in normalized parameter space."""
    p=np.asarray(grid,float)
    uv=np.asarray(uv,float)
    if p.ndim!=3 or p.shape[-1]!=3 or min(p.shape[:2])<2 or uv.shape[-1]!=2 or not np.isfinite(uv).all() or np.any((uv<0)|(uv>1)):
        raise ValueError('Invalid grid or UV')
    size=np.array(p.shape[:2])-1
    xy=uv*size
    ij=np.minimum(xy.astype(int),size-1)
    i,j=np.moveaxis(ij,-1,0)
    u,v=np.moveaxis(xy-ij,-1,0)[...,None]
    return (1-u)*((1-v)*p[i,j]+v*p[i,j+1])+u*((1-v)*p[i+1,j]+v*p[i+1,j+1])


def pleat(grid, phase, amplitude, sharpness=.35):
    """Asymmetric ridge/trough profile with caller-supplied phase in radians."""
    if not 0<=sharpness<1:
        raise ValueError('sharpness must be in [0,1)')
    return offset_sheet(grid,np.asarray(amplitude)*np.sin(phase+sharpness*np.sin(phase)))


def separate_layers(layers, normals, gap):
    """Enforce ordered spacing along shared unit directions at registered samples."""
    p = np.array(layers, dtype=float, copy=True)
    if p.ndim < 3 or p.shape[0] < 2 or p.shape[-1] != 3 or not np.isfinite(p).all():
        raise ValueError('Expected at least two registered point arrays')
    n = np.broadcast_to(unit(normals), p.shape[1:])
    gaps = np.broadcast_to(gap, p[1:].shape[:-1])
    if np.any(gaps < 0) or not np.isfinite(gaps).all():
        raise ValueError('Expected finite nonnegative spacing')
    for i, g in enumerate(gaps):
        height = np.sum((p[i+1]-p[i])*n, axis=-1)
        p[i+1] += np.maximum(g-height, 0)[..., None]*n
    return p


def coons(bottom,top,left,right):
    """Transfinite patch. Opposite boundary curves run in the same direction."""
    a,b,c,d=[np.asarray(v,float) for v in (bottom,top,left,right)]
    if (a.shape!=b.shape or c.shape!=d.shape or min(len(a),len(c))<2 or
        any(x.ndim!=2 or x.shape[1]!=3 or not np.isfinite(x).all() for x in (a,b,c,d))
        or not np.allclose([a[0],a[-1],b[0],b[-1]],[c[0],d[0],c[-1],d[-1]])):
        raise ValueError("expected compatible curves and coincident corners")
    u=np.linspace(0,1,len(a))[None,:,None]
    v=np.linspace(0,1,len(c))[:,None,None]
    corners=(1-v)*((1-u)*a[0]+u*a[-1])+v*((1-u)*b[0]+u*b[-1])
    p=(1-v)*a+v*b+(1-u)*c[:,None]+u*d[:,None]-corners
    k=len(a)
    f=[(i,i+1,i+k+1,i+k) for i in range(k*(len(c)-1)) if i%k!=k-1]
    return p.reshape(-1,3),f


def smooth_loft(rings,steps=4,cap=False):
    """C1 Hermite interpolation through aligned rings, preserving every input station.

    Returns (positions, faces, rest) where rest is a linear correspondence cage
    for transferring attributes from the coarse loft.
    """
    a=np.asarray(rings,float)
    if a.ndim!=3 or a.shape[2]!=3 or len(a)<2 or not isinstance(steps,int) or steps<1:
        raise ValueError('invalid loft or steps')
    chord=np.linalg.norm(np.diff(a,axis=0),axis=-1).mean(axis=1)
    if np.any(chord<1e-10) or not np.isfinite(chord).all():
        raise ValueError('degenerate ring interval')
    tangent=np.gradient(a,np.r_[0,chord.cumsum()],axis=0)
    i=np.repeat(np.arange(len(chord)),steps)
    t=np.tile(np.arange(steps)/steps,len(chord))[:,None,None]
    rest=(1-t)*a[i]+t*a[i+1]
    p=a[i]+(a[i+1]-a[i])*t*t*(3-2*t)
    p+=chord[i,None,None]*t*(1-t)*((1-t)*tangent[i]-t*tangent[i+1])
    xyz,faces=loft(np.concatenate((p,a[-1:])),cap=cap)
    return xyz,faces,np.concatenate((rest,a[-1:])).reshape(-1,3)
