"""Visible triangle rasterization. Visibility is discrete, interior attributes differentiable."""
import numpy as np
from .projection import project_camera

def raster(p, faces, camera, shape, stride=1):
    """Return integer pixel positions, visible triangle indices and perspective weights."""
    h,w=shape
    if stride<1 or not len(faces):
        raise ValueError('invalid grid')
    uv,_=project_camera(p,camera)
    depth=p@camera[2,:3]+camera[2,3]
    if np.linalg.norm(camera[2,:3])<1e-10:
        ray=np.cross(camera[0,:3],camera[1,:3])
        order=p@(ray/np.linalg.norm(ray))
    else:
        order=depth
    t=uv[faces]/stride
    lo=np.maximum(0,np.ceil(t.min(1))).astype(int)
    hi=np.minimum([(w-1)//stride,(h-1)//stride],np.floor(t.max(1))).astype(int)
    size=(hi-lo+1).clip(0)
    count=size.prod(1)
    ix=np.repeat(np.arange(len(t)),count)
    r=np.arange(len(ix))-np.repeat(count.cumsum()-count,count)
    xy=lo[ix]+np.column_stack((r%size[ix,0],r//size[ix,0]))
    a,b,c=t[ix].transpose(1,0,2)
    def det(x,y):return x[:,0]*y[:,1]-x[:,1]*y[:,0]
    d=det(b-a,c-a)
    safe=np.where(abs(d)>1e-9,d,1.)
    u=det(xy-a,c-a)/safe
    v=det(b-a,xy-a)/safe
    bary=np.column_stack([1-u-v,u,v])
    keep=(bary.min(1)>=-1e-9)&(abs(d)>1e-9)
    xy,ix,bary=xy[keep]*stride,ix[keep],bary[keep]
    weights=bary/depth[faces[ix]]
    weights/=weights.sum(1,keepdims=True)
    z=(weights*order[faces[ix]]).sum(1)
    key=xy[:,1]*w+xy[:,0]
    sort=np.lexsort((z,key))
    pick=sort[np.unique(key[sort],return_index=True)[1]]
    return xy[pick],ix[pick],weights[pick]


def pixels(p,tri,camera,xy,weights,attribute):
    """Scalar vertex texture and derivative w.r.t. each of the three world positions."""
    color=attribute[tri]
    value=(color*weights).sum(1)
    m=camera[:2,:3]-xy[:,:,None]*camera[2,:3]
    e=p[tri[:,1:]]-p[tri[:,0,None]]
    jac=e@m.transpose(0,2,1)
    slope=np.linalg.solve(jac,(color[:,1:]-color[:,:1])[...,None])
    grad=-(m.transpose(0,2,1)@slope).squeeze(-1)
    return value,weights[:,:,None]*grad[:,None,:]


def curve_samples(src,dst,spacing=3):
    """Resample corresponding ordered polylines, returning target normals."""
    if len(src)<2 or src.shape!=dst.shape or spacing<=0:
        raise ValueError('invalid curve')
    delta=np.diff(dst,axis=0)
    n=np.maximum(1,np.ceil(np.linalg.norm(delta,axis=1)/spacing)).astype(int)
    i=np.repeat(np.arange(len(n)),n)
    t=((np.arange(len(i))-np.repeat(n.cumsum()-n,n)+.5)/n[i])[:,None]
    normal=delta[i][:,::-1]*[-1,1]
    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-9)
    def sample(x):return x[i]+t*(x[i+1]-x[i])
    return sample(src),sample(dst),normal


def strain_matrix(basis,edges,weight):
    """Quadratic cost on displacement differences, weighted by region stiffness."""
    d=basis[edges[:,0]]-basis[edges[:,1]]
    return d.T@(d*np.broadcast_to(weight,(len(d),))[:,None])/len(d)
