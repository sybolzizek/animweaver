"""Stabilize the edges of an isolated, upright photo before cylindrical transfer."""
import cv2
import numpy as np

def strip(im,*,metal=False):
    rgb=np.asarray(im.convert('RGB'))
    h,w=rgb.shape[:2]
    mask=cv2.morphologyEx((rgb.max(2)>12).astype('uint8'),cv2.MORPH_CLOSE,np.ones((17,7),'uint8'))
    if (mask.sum(1)<.18*w).any():raise ValueError('Incomplete source strip')
    def smooth(v):return cv2.GaussianBlur(v.astype('f')[:,None],(1,43),9)
    lo=smooth(mask.argmax(1));hi=w-1-smooth(mask[:,::-1].argmax(1))
    u=np.linspace(.06,.94,512)[None,:]
    x=(lo+(hi-lo)*u).astype('f')
    src=cv2.remap(rgb,x,np.indices(x.shape)[0].astype('f'),cv2.INTER_CUBIC).astype('f')/255
    broad=cv2.GaussianBlur(src,(0,0),.095*h)
    if metal:
        result=src*.65+.16*(src-broad)+.047
    else:
        result=.502+(src-broad)*.92+(broad-np.median(broad,axis=(0,1)))*.35
    return np.clip(result*255,0,255).astype('uint8')

