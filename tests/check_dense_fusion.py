from operators.surface_edit.dense import robust_field,consistent_flow
import numpy as np
a=np.ones((2,80,80))*3
w=np.ones_like(a)
a[0,40,40]=100
a[1,:10]=np.nan;w[1,:10]=0
v=robust_field(a,w,radii=[6,3],tolerance=2)
assert np.max(abs(v-3))<.05
img=np.random.default_rng(7).integers(0,256,(192,192),dtype='uint8')
f,c=consistent_flow(img,np.roll(img,4,1))
assert abs(np.median(f[20:-20,20:-20,0])-4)<.5 and np.median(c)>.7
