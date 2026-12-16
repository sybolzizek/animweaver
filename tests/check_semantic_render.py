import numpy as np
from operators.surface_edit.semantic_render import dense_pairs, fit_splats, render_loss

a=np.random.default_rng(5).integers(0,255,(80,80),dtype=np.uint8)
u=np.array([[30,40],[50,40]])
s,t,labels,w=dense_pairs(a,a,u,u,[0,1])
assert len(s)>10 and np.array_equal(s,t) and set(labels)=={0,1}
m=np.array([[1.,0,0,0],[0,1.,0,0],[0,0,.01,1]])
p=np.array([[-1.,0.,0.],[1.,0.,0.]])
goal=p[:,:2]+[[0,1],[0,3]]
w=np.ones(2)
def loss(q):
    return render_loss(q,m,goal,w,2.)
_,g=loss(p)
for i in range(6):
    h=np.eye(6)[i].reshape(2,3)*1e-5
    assert abs((loss(p+h)[0]-loss(p-h)[0])/2e-5-g.flat[i])<1e-7
v=[(np.arange(2),m,goal,w)]
c,_=fit_splats(p,np.eye(2),v,scales=(2,),mirror=([(0,1)],0,1.))
assert abs(c[0,1]-c[1,1])<.1 and loss(p+c)[0]<loss(p)[0]
from operators.surface_edit.semantic_render import FACE_SEEDS
ids=np.concatenate(list(FACE_SEEDS.values()))
assert len(np.unique(ids))==len(ids)==66 and ids.max()<468

