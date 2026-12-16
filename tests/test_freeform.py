import numpy as np
from operators.freeform import Cage,project,sphere,sweep,path,attach
from collections import Counter
def test_fit():
 p=np.random.default_rng(84).random((128,3))
 c=Cage([0]*3,[1]*3,(2,2,2))
 c.fit(p,p*[2,1,.5]+.2)
 assert np.allclose(c([[.5]*3]),[[1.2,.7,.45]],atol=.001)
def test_surface():
 sdf=sphere(np.zeros(3),1)
 q,e=project(np.eye(3)*.1,sdf,.05)
 assert e.max()<1e-5 and np.allclose(q,np.eye(3)*1.05)
 assert project(np.zeros((1,3)),sdf)[1].max()>0
def test_closed():
 q=attach(path([[0,0,0],[1,1,1],[2,1,2]]),[0,0,.1],[2,1,2.2])
 assert np.allclose(q[[0,-1]],[[0,0,.1],[2,1,2.2]])
 v,f=sweep(q,.08,.04)
 edges=Counter((i,j) for face in f for i,j in zip(face,face[1:]+face[:1]))
 assert all(k==1 and edges[j,i]==1 for (i,j),k in edges.items())
if __name__=='__main__':
 test_fit();test_surface();test_closed()
