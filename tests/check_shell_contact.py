import numpy as np
from operators.surface_edit.contact import shell_contact
p=np.array([[0,0,-1],[0,0,2],[0,0,-3],[0,0,-1.]])
d,g=shell_contact(p,p*0,[[0,0,2]]*4,[1,1,1,0])
assert .06<g[0]+d[0,2]<.062 and d[1,2]<.00001
assert d[2,2]==1.6 and not d[3].any() and not d[:,:2].any()
