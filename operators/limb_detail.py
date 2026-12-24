"""Transfer band-limited anatomy deltas and a masked photo to a posed limb."""
import numpy as np
import cv2
from scipy.sparse import csr_matrix
from .limb_register import refit,wrap_coordinates
from .mh_core import read_core


def capture(scan,core,targets,side,source,*,gain=1.0):
    rest,bones=refit(scan,core,targets)
    _,faces,_,_=read_core(core,targets)
    # Preserve the fitted silhouette at joint ends. Extract local curvature
    # from the scanned topology rather than inflating all vertices.
    edges=np.vstack([np.stack([f,np.roll(f,1)],1) for f in faces])
    graph=csr_matrix((np.ones(len(edges)),edges.T),shape=(len(rest),)*2)
    graph=graph+graph.T
    avg=graph.multiply(1/np.maximum(1,graph.sum(1))).tocsr()
    axis=bones[side]
    coord=wrap_coordinates(rest,axis)
    mask=np.clip(axis[2],0,1)*np.clip((1-coord[:,1])*6,0,1)*np.clip(coord[:,1]*8,0,1)
    broad=rest.copy()
    for _ in range(10):broad=.5*(broad+avg@broad)
    # Only keep normal displacement, bounded by local edge length.
    norms=np.zeros_like(rest)
    for face in faces:
        p=rest[face]
        norms[face]+=np.cross(p[1]-p[0],p[-1]-p[0])
    norms/=np.maximum(1e-9,np.linalg.norm(norms,axis=1,keepdims=True))
    radius=np.linalg.norm(axis[1]-axis[0])*.014
    delta=np.sum((rest-broad)*norms,1)
    relief=norms*(mask*np.clip(gain*delta,-radius,radius))[:,None]
    # Extract the visible skin strip by connected colour support. Keep
    # interior pigment including tattoo; never stretch the silhouette edge.
    rgb=np.asarray(source.convert('RGB'))
    h,w=rgb.shape[:2]
    r,g,b=rgb.astype('f').transpose(2,0,1)
    seed=((r-b>12)&(g>b)&(r>49)).astype('uint8')
    seed=cv2.morphologyEx(seed,cv2.MORPH_CLOSE,np.ones((11,11),'uint8'))
    n,labels,stats,_=cv2.connectedComponentsWithStats(seed)
    if n<2:raise ValueError('No skin in crop')
    valid=labels==1+stats[1:,4].argmax()
    good=valid.sum(1)>w*.1
    if good.sum()<h*.5:raise ValueError('Check exposed limb crop')
    def smooth(v):
        y=np.arange(h)
        return cv2.GaussianBlur(np.interp(y,y[good],v[good])[:,None],(1,17),3)
    lo=smooth(valid.argmax(1));hi=w-1-smooth(valid[:,::-1].argmax(1))
    theta=np.linspace(-np.pi,np.pi,768)[None,:]
    x=lo+(.5+.43*np.sin(theta))*(hi-lo)
    im=cv2.remap(rgb,x.astype('f'),np.indices(x.shape)[0].astype('f'),cv2.INTER_CUBIC).astype('f')
    # Suppress broad photographic light but keep markings and pore contrast.
    tone=np.median(im,axis=(0,1))
    flat=cv2.GaussianBlur(im,(0,0),h*.085)
    detail=(im-tone)*.84-(flat-tone)*.54
    field=detail*np.clip(np.cos(theta)*2,0,1)[:,:,None]
    return dict(rest=rest,offset=relief,uv=np.c_[coord[:,0]/(2*np.pi)+.5,1-coord[:,1]],weight=mask),np.clip(128+field,0,255).astype('uint8')
