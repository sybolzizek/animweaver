"""Bilateral contour recovery for tinted lenses from a close-up. Front view with roll."""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d,map_coordinates,distance_transform_edt
from scipy.optimize import minimize
from .wear_evidence import read


def recover(base,desc):
    rgb=read(base,desc,(512,304))
    h,w=rgb.shape[:2]
    lum=rgb.mean(2).astype('u1')
    threshold,mask=cv2.threshold(lum,0,255,cv2.THRESH_OTSU|cv2.THRESH_BINARY_INV)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((11,11),'u1'))
    groups=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
    valid=[c for c in groups if cv2.contourArea(c)>w*h*.05 and
           np.all(c.min((0,1))>0) and np.all(c.max((0,1))<[w-1,h-1])]
    if not valid:raise ValueError('Need one complete dark lens separated from hair')
    poly=cv2.convexHull(max(valid,key=cv2.contourArea))[:,0].astype(float)
    dist=np.r_[0,np.linalg.norm(np.diff(np.vstack([poly,poly[0]]),axis=0),axis=1).cumsum()]
    poly=gaussian_filter1d(np.stack([np.interp(np.arange(144)*dist[-1]/144,dist,np.r_[a,a[0]]) for a in poly.T],1),3,axis=0,mode='wrap')
    center=(poly.min(0)+poly.max(0))/2
    if center[0]<w/2:
        poly[:,0]=w-1-poly[:,0]
        center[0]=w-1-center[0]
        rgb=rgb[:,::-1];lum=lum[:,::-1]
    edges=cv2.Canny(lum,38,105)
    error=distance_transform_edt(edges==0)
    def reflection(a,x,y):
        axis=np.array([np.cos(a),np.sin(a)])
        return poly-2*((poly-[x,y])@axis)[:,None]*axis
    def cost(params):
        xy=reflection(*params)
        sample=map_coordinates(error,xy[:,::-1].T,order=1,cval=30)
        other=xy.mean(0)
        return np.mean(np.minimum(14,sample))+.01*abs(other[0]+center[0]-w)
    fits=[minimize(cost,[a,w*.5,h*.5],method='Powell',bounds=[(-.44,.44),(.45*w,.55*w),(.35*h,.65*h)]) for a in [-.21,0,.21]]
    best=min(fits,key=lambda r:r.fun)
    a,x,y=best.x
    axis=np.array([np.cos(a),np.sin(a)])
    lateral=np.array([-axis[1],axis[0]])
    coords=(poly-[x,y])@np.stack([axis,lateral],1)
    coords[:,1]-=np.mean(coords[:,1])
    ij=np.rint(poly*.72+center*.28).astype(int)
    swatches=rgb[ij[:,1],ij[:,0]]
    return dict(contour=coords,colors=swatches,mirror_error=best.fun,roll=a)

