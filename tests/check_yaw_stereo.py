import numpy as np
from operators.surface_edit.dense import yaw_stereo
a=np.random.default_rng(3).integers(0,256,(96,400),dtype=np.uint8)
angle=np.deg2rad(30)
import cv2
y,x=np.indices(a.shape,dtype='f')
b=cv2.remap(a,((x+12-199.5)/np.cos(angle)+199.5).astype('f'),y,cv2.INTER_LINEAR)
d,ok=yaw_stereo(a,b,yaw=angle,scale=4,offset=-4,depth_range=(0,10))
assert ok.mean()>.6 and abs(np.median(d[ok])-4)<.1
