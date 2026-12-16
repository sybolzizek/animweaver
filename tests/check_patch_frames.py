import numpy as np
from operators.surface_edit.patch_frames import patch_frame,section_penalty,shell_rows
p=np.array([[-1.,-1,0],[1.,-1,0],[1.,1,0],[-1.,1,0]])
f=np.array([[0,1,2],[0,2,3]])
w,F=patch_frame(p,f,np.zeros(3),[3,3,3],[0,0,1],[1,0,0])
assert np.allclose(F,np.eye(3)) and np.all(w>0)
D=np.zeros((4,3,2))
D[:,0,0]=1
D[:,1,1]=p[:,1]
h,n=section_penalty(p,np.array([[0,1],[2,3]]),D,np.zeros(3),F,[0])
assert n==[2] and h[0,0]==0 and h[1,1]>0
shell=np.array([[1.,0,0]])
v=np.array([[1.1,0,0]])
E=np.zeros((3,2));E[0,1]=1
a,g=shell_rows(v,D[:1],shell,np.zeros(3),E,np.array([.1,.1]))
assert np.allclose(g,.05) and np.allclose(a,[[1,-1]])
