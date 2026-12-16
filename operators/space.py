"""Implicit forms and camera-space constraints for freeform.Cage."""
import numpy as np

def combine(a,b,mode='union',smooth=0):
    if mode not in ('union','cut','intersect') or smooth<0:raise ValueError('invalid CSG')
    def field(p):
        x,y=a(p),b(p)
        if mode=='cut':y=-y
        sign=1 if mode=='union' else -1
        z=np.minimum(sign*x,sign*y)
        if smooth:z-=np.maximum(0,smooth-abs(x-y))**2/(4*smooth)
        return sign*z
    return field

def mesh_field(vertices,faces):
    """Closed oriented triangles, negative inside. Optional trimesh and rtree."""
    import trimesh
    m=trimesh.Trimesh(vertices,faces,process=False)
    if not m.is_volume:raise ValueError('Expected watertight oriented volume')
    def field(p):
        q=np.asarray(p,float)
        flat=q.reshape(-1,3)
        if not len(flat):return np.empty(q.shape[:-1])
        return -np.concatenate([trimesh.proximity.signed_distance(m,k)
                                for k in np.array_split(flat,(len(flat)+511)//512)]).reshape(q.shape[:-1])
    return field

def surface(field,lo,hi,resolution=64):
    from skimage.measure import marching_cubes
    axes=[np.linspace(a,b,resolution) for a,b in zip(lo,hi)]
    spacing=(np.asarray(hi)-lo)/(resolution-1)
    if len(axes)!=3 or np.any(spacing<=0):raise ValueError('invalid domain')
    yz=np.stack(np.meshgrid(*axes[1:],indexing='ij'),-1)
    grid=np.stack([field(np.dstack([np.full(yz.shape[:2],x),yz])) for x in axes[0]])
    if not np.isfinite(grid).all():raise ValueError('nonfinite field')
    if any(np.min(np.take(grid,[0,-1],axis=i))<=0 for i in range(3)):
        raise ValueError('surface touches domain boundary')
    v,f,_,_=marching_cubes(grid,0,spacing=spacing,allow_degenerate=False)
    a,b,c=v[f].transpose(1,0,2)
    if (a*np.cross(b,c)).sum()<0:f=f[:,::-1].copy()
    return v+lo,f

def project_camera(p,matrix):
    m=np.asarray(matrix,float)
    if m.shape!=(3,4):raise ValueError('3x4 camera expected')
    q=np.asarray(p)@m[:,:3].T+m[:,3]
    if not np.isfinite(q).all() or (q[:,2]<=1e-8).any():raise ValueError('invalid projection depth')
    uv=q[:,:2]/q[:,2:]
    return uv,(m[:2,:3]-uv[:,:,None]*m[2,:3])/q[:,2:,None]

def fit_views(cage,vertices,views,steps=18,ridge=.03,directions=48,curvature=True):
    """Each observation has camera and optional (indices, xy) landmarks and/or outline xy.
    Outline supports constrain only the convex envelope. Fixed cameras. Returns loss history."""
    if not views or ridge<=0 or directions<4:raise ValueError('invalid solver input')
    p=np.asarray(vertices,float);w=cage.weights(p)
    prior=cage.delta.reshape(-1,3).copy()
    # Penalize bending rather than size so global linear changes are unconstrained.
    controls=len(prior)
    regularizer=np.eye(controls)
    if curvature:
        grid=regularizer.reshape(*cage.delta.shape[:3],controls)
        second=np.vstack([np.diff(grid,n=2,axis=i).reshape(-1,controls) for i in range(3)])
        regularizer=.001*regularizer+second.T@second*.04
    penalty=np.kron(regularizer,np.eye(3))
    theta=np.arange(directions)*2*np.pi/directions
    normals=np.stack([np.cos(theta),np.sin(theta)],1)
    def evaluate(x,derive):
        q=p+w@x
        err=[];jac=[]
        for view in views:
            uv,j=project_camera(q,view['camera'])
            if 'landmarks' in view:
                ids,goal=view['landmarks'];ids=np.asarray(ids,int)
                err.append((uv[ids]-goal).ravel())
                if derive:jac.append(np.einsum('ij,ikl->ikjl',w[ids],j[ids]).reshape(-1,x.size))
            if 'outline' in view:
                h=uv@normals.T
                ids=h.argmax(0)
                err.append(h.max(0)-(np.asarray(view['outline'])@normals.T).max(0))
                if derive:jac.append(np.einsum('ij,ikl,ik->ijl',w[ids],j[ids],normals).reshape(-1,x.size))
        if not err:raise ValueError('missing constraints')
        r=np.concatenate(err)
        return r,np.vstack(jac) if derive else None,float(r@r+ridge*np.sum((x-prior)*(regularizer@(x-prior))))
    x=prior.copy();history=[]
    for _ in range(steps):
        r,j,loss=evaluate(x,True);history.append(loss)
        dx=np.linalg.solve(j.T@j+ridge*penalty,j.T@r+ridge*penalty@(x-prior).ravel()).reshape(x.shape)
        for alpha in [1,.5,.25,.125,.0625]:
            trial=x-alpha*dx
            try:new=evaluate(trial,False)[2]
            except ValueError:continue
            if new<loss:break
        else:break
        x=trial
        if loss-new<1e-10:break
    cage.delta[:]=x.reshape(cage.delta.shape)
    return history+[evaluate(x,False)[2]]

def flow(seeds,field,step,count):
    """Midpoint integration, normalized signed directions."""
    def direction(p):
        v=np.asarray(field(p),float)
        n=np.linalg.norm(v,axis=-1,keepdims=True)
        if not np.isfinite(n).all() or np.any(n<1e-10):raise ValueError('undefined field')
        return v/n
    p=np.array(seeds,float);paths=[p]
    for _ in range(count):
        p=p+step*direction(p+.5*step*direction(p))
        paths.append(p)
    return np.stack(paths,axis=-2)
