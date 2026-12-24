"""Denoise a transparent strand render and retain measured guide-scale contrast."""
import numpy as np
import cv2 as cv

def layer(image,rgba,paths,projection,weight):
    h,w=image.shape[:2]
    x,y,W,H=cv.boundingRect(np.ascontiguousarray(rgba[:,:,3]))
    if W<2 or H<2:return
    cut=np.s_[y:y+H,x:x+W]
    a=rgba[cut].astype('f')/255
    mask=a[:,:,3]
    # Filter premultiplied energy without borrowing from the plate.
    blur=lambda t:cv.GaussianBlur(t,(0,0),1.68)
    soft=blur(mask)
    color=blur(np.minimum(a[:,:,:3],.36)*mask[:,:,None])/(soft[:,:,None]+.002)
    color*=np.array([1.24,1.11,1.02])
    ndc=paths@projection[:,:3].T+projection[:,3]
    xy=(ndc[:,:,:2]/np.maximum(.001,ndc[:,:,3:])*[.5,-.5]+.5)*[w,h]-[x,y]
    # Accumulate subpixel projected strands. Subtract the local mean to avoid
    # changing the silhouette or painting across holdouts.
    lines=np.round(xy*16).astype('i')
    raster=np.zeros((H,W),'uint8')
    cv.polylines(raster,list(lines[::5]),False,205,1,cv.LINE_AA,4)
    strength=(raster.astype('f')-blur(raster.astype('f')))/255
    hair=color+strength[:,:,None]*.078
    alpha=weight*(.36*mask+.64*soft)
    image[cut]+=(np.clip(hair,0,1)*255-image[cut])*alpha[:,:,None]
