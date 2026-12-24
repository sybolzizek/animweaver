"""Constrained second pass over an existing calibrated AnimWeaver portrait."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.ndimage import map_coordinates,gaussian_filter
from operators.surface_edit.quality import inspect_surface
from .profile_rays import ProfileRays,profile_trace
from .semantic_support import face_probability,fuse
from .surface_pass import parse_views


def view_locked(p,f,camera,profile,anchor,protected,limit):
    """Optimize one scalar per free point in the front camera null space."""
    ray=np.cross(*camera[:,:3])
    ray/=np.linalg.norm(ray)
    free=np.flatnonzero(~protected)
    n=len(p)
    lift=sp.kron(sp.eye(n,format='csr')[:,free],ray[:,None],format='csr')
    edges=np.vstack((f[:,:2],f[:,1:],f[:,[2,0]]))
    g=sp.csr_matrix((np.ones(len(edges)),edges.T),shape=(n,n))
    g=g+g.T
    degree=sp.diags(g.sum(axis=1).A1)
    L=degree-g
    lap=sp.diags(1/np.maximum(1,degree.diagonal()))@L
    prior=(.035*sp.eye(n)+3.4*lap.T@lap+.063*L).tocsr()[free][:,free]
    J,b,w=anchor
    A=J@lift
    prior+=A.T@sp.diags(w)@A
    rhs=A.T@(b*w)
    q=p.copy()
    for _ in range(6):
        J,b,w=profile.system(p,q)
        A=J@lift
        d=spsolve(prior+A.T@sp.diags(w)@A,rhs+A.T@(w*b))
        step=(lift@np.clip(d,-limit,limit)).reshape(-1,3)
        for alpha in (.65,.32,.16,.08,.04):
            test=q+alpha*(p+step-q)
            if inspect_surface(p,test,f,strict=False,min_normal_dot=.4)['within_bounds']:
                q=test
                break
        else:break
    if not np.isfinite(q).all() or np.max(abs((q-p)@camera[:,:3].T))>1.e-6:
        raise ValueError('Frontal lock failed')
    return q


def observations(folder,sheet,*,dense=False):
    # Use the same detector, topology, camera convention and semantic confidence as portrait.
    import fit,atlas
    from multiview import raw_detect
    from PIL import Image,ImageOps
    model=np.load(folder/'mesh.npz')
    masks=np.load(folder/'atlas.npz')
    p=model['vertices'].astype(float)
    f=model['faces'].astype(int)
    n=np.load(folder/'controls.npz')['expression'].shape[1]
    if not np.array_equal(f,fit.F) or model['profile_cam'].size!=4:
        raise ValueError('Requires matching FLAME topology and a calibrated profile')
    fs=f[f.max(1)<n]
    with Image.open(sheet) as im:
        w,h=ImageOps.exif_transpose(im).size
    refs=[(sheet,(round(i*w/3),0,round((i+1)*w/3),h)) for i in range(3)]
    detected=[raw_detect(*ref,True) for ref in refs]
    labels=parse_views([im for im,lm in detected])
    trace,support=profile_trace(*detected[2],probability=face_probability(labels[2],neck=True))
    profile=ProfileRays(trace,model['profile_cam'],fs,support=support,features=True)
    front,oblique=model['cameras']
    pts,confidence,_=fuse(detected[1][1][:,:2],labels[1])
    ids,bary=fit.ids,fit.bary
    A=sp.csr_matrix((bary.ravel(),(np.arange(len(ids)).repeat(3),ids.ravel())),shape=(len(ids),n))
    R=oblique[:,:3];scale=np.linalg.norm(R[0])
    err=(pts[:len(ids)]-A@p[:n]@R.T-oblique[:,3])/scale
    wt=confidence[:len(ids)]*np.minimum(1,2/np.maximum(.01,np.linalg.norm(err,axis=1)))
    anchor=(sp.kron(A,R/scale,format='csr'),err.ravel(),wt.repeat(2))
    fixed=np.logical_or.reduce([masks[k][:n]>.1 for k in ('lids','eyeballs','ears','scalp','lips')])
    q=p.copy()
    views=[atlas.view(r,p,k,model['profile_cam']) for r,k in zip(refs,['front','oblique','side'])]
    if dense:
        from .surface_pass import sample_views,normal_rows,estimate_relief
        side=np.linalg.lstsq(np.c_[p,np.ones(len(p))],views[2][0][:,:2],rcond=None)[0].T
        measurements,_,_=sample_views(p[:n],fs,[front,oblique,side],
                                       [im for im,lm in detected],parsed=labels)
        field=estimate_relief(p[:n],fs,measurements,tolerance=5,max_offset=4,normal_angle=32,soft_offset=True)
        rows=normal_rows(p[:n],fs,field)
        if rows is None:raise ValueError('Insufficient paired normal evidence')
        print('Supported samples',field.report['supported'],flush=True)
        idx=np.flatnonzero(field.weight>0)
        J=sp.csr_matrix((field.normal[idx].ravel(),(np.arange(len(idx)).repeat(3),
                        (3*idx[:,None]+np.arange(3)).ravel())),shape=(len(idx),n*3))
        anchor=(sp.vstack([anchor[0],J,rows.matrix]),np.r_[anchor[1],field.offset[idx],rows.target],
                np.r_[anchor[2],field.weight[idx],np.ones(len(rows.target))])
    q[:n]=view_locked(p[:n],fs,front,profile,anchor,fixed,limit=.06*np.linalg.norm(np.diff(np.load(folder/'controls.npz')['joints'][-2:],axis=0)))
    views=[atlas.view(r,q,k,model['profile_cam']) for r,k in zip(refs,['front','oblique','side'])]
    density,comb,relative=beard_map(q,fs,views,detected,labels)
    gain=socket_pigment(folder,p,fs,masks['uv'][:len(f)][f.max(1)<n],density,relative)
    return dict(source=p,fit=q,faces=fs,density=density,comb=comb,front=front,gain=gain)


def socket_pigment(folder,p,f,uv,density,relative):
    """Estimate missing low-frequency stubble from the discrepancy with the bake.
    Work in ratios to avoid baking the exposure of a particular view into the skin.
    """
    from PIL import Image
    tex=np.asarray(Image.open(folder/'Pigment.png').convert('RGB')).mean(2)/255
    xy=(uv*.82+uv.mean(1,keepdims=True)*.18).reshape(-1,2)
    lum=map_coordinates(tex,[(1-xy[:,1])*(len(tex)-1),xy[:,0]*(tex.shape[1]-1)],order=1)
    sampled=np.bincount(f.ravel(),weights=lum,minlength=len(p))/np.maximum(
        1,np.bincount(f.ravel(),minlength=len(p)))
    ref=np.percentile(sampled[np.unique(f)],72)
    error=np.log(np.clip((relative+.04)/(.04+sampled/ref),.36,1.))
    edges=np.vstack([f[:,:2],f[:,1:],f[:,[2,0]]])
    adj=sp.csr_matrix((np.ones(len(edges)),edges.T),shape=(len(p),len(p)))
    adj=adj+adj.T
    graph=sp.diags(1/np.maximum(1,adj.sum(1).A1))@adj
    confidence=np.clip(density+graph@density,0,1)
    residual=confidence*error
    return np.exp(residual+graph@residual)


def beard_map(p,f,views,detected,labels):
    """Fuse image texture and unoriented structure tensors with visibility tests."""
    normals=np.zeros_like(p)
    a,b,c=p[f].transpose(1,0,2)
    for ids in f.T:np.add.at(normals,ids,np.cross(b-a,c-a))
    normals/=np.maximum(1.e-8,np.linalg.norm(normals,axis=1,keepdims=True))
    weights=np.zeros(len(p));dens=np.zeros(len(p));direction=np.zeros_like(p)
    relative=np.zeros(len(p))
    for (uv,axis,zbuf,*_), (rgb,lm), prob in zip(views,detected,labels):
        def sample(img):
            return map_coordinates(img,uv[:,1::-1].T,order=1,mode='constant')
        gray=rgb.mean(2)/255.
        size=(lm[152,1]-lm[[468,473],1].mean())/108
        skin=prob[:,:,1]
        visible=(uv[:,2]>=sample(zbuf)-1.7*size)*np.maximum(0,normals@axis)**2
        if np.sum(skin>.7)<100:continue
        light=np.percentile(gray[skin>.7],72)
        texture=gaussian_filter(abs(gray-gaussian_filter(gray,size)),size*2)
        dark=np.clip((light-gaussian_filter(gray,size*1.2))/(.66*light),0,1)
        # Neck shadow alone contributes little. Reject lips, nostrils and scalp.
        gate=skin+.24*prob[:,:,17]
        field=gate*dark**1.65*np.clip(texture/.032,.12,1.)
        below=np.clip((uv[:,1]-lm[2,1])/max(1,size*3),0,1)
        weights+=visible
        relative+=visible*sample(gaussian_filter(gray,size*1.2))/max(.01,light)
        dens+=visible*below*sample(field)
        dy,dx=np.gradient(gaussian_filter(gray,.6))
        xx,yy,xy=[sample(gaussian_filter(v,size*2)) for v in (dx*dx,dy*dy,dx*dy)]
        angle=.5*np.arctan2(2*xy,xx-yy)+np.pi/2
        J=np.linalg.lstsq(np.c_[p,np.ones(len(p))],uv[:,:2],rcond=None)[0][:3]
        comb=np.stack([np.cos(angle),np.sin(angle)],1)@np.linalg.pinv(J)
        comb*=np.where(comb[:,1:2]>0,-1.,1.)
        coherence=np.hypot(xx-yy,2*xy)/(xx+yy+1.e-8)
        direction+=comb*(visible*coherence*size)[:,None]
    return (dens/np.maximum(.18,weights),direction/np.maximum(.18,weights[:,None]),
            np.divide(relative,weights,out=np.ones_like(relative),where=weights>.18))

