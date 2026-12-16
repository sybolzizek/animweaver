import numpy as np
import cv2
from operators.surface_edit.multiview import match_views, continuous_offsets, split_light

a = np.random.default_rng(12).integers(25, 115, (128,128), dtype=np.uint8)
r,l = split_light(a)
assert np.allclose(np.exp(r+l),a+4,atol=.001)
assert np.max(abs(split_light(2*a+4)[0]-r)) < .001
p = np.array([[x,y,0.] for x in range(30,100,5) for y in range(30,100,5)])
views=[]
for z in [0.,-1.]:
    m=np.array([[1,0,z,0],[0,1,0,0],[0,0,0,1]])
    views.append((m,a,np.roll(a, int(4+2*z),axis=1),np.ones(len(p))))
result=match_views(p,views,tolerance=1)
assert result['accepted'].mean()>.8
assert np.allclose(np.median(result['offset'],axis=0),[4,0,2],atol=.6)
d=np.zeros((21,3))
d[10]=1
u=continuous_offsets(np.column_stack([np.arange(20),np.arange(1,21)]),d,np.ones(21))
assert 0<u[9,0]<u[10,0]<1
assert np.linalg.norm(np.diff(u,2,axis=0))<np.linalg.norm(np.diff(d,2,axis=0))
