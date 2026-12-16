import numpy as np
from operators.surface_edit.eye_feedback import rank_eyes
e=np.zeros((2,3,5));e[:,0,0]=.05;e[:,1,0]=.01
g=np.array([[.25,.29,.19],[.25,.28,.30]])
assert rank_eyes(e,g,np.array([[0.,0.,1.],[0.,0.,1.]]))[0]==1
