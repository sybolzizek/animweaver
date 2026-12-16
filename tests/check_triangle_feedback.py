import numpy as np
from operators.surface_edit.triangle_feedback import raster,pixels,curve_samples,strain_matrix
from operators.surface_edit.semantic_render import surface_labels, label_spans
p=np.array([[1.,1.,0.],[9.,1.,.4],[1.,9.,.2]])
f=np.array([[0,1,2]])
attr=np.array([1.,.25,.32])
for r in [0.,.2]:
    M=np.array([[1.,0,0,0],[0,1.,0,0],[0,0,r,1.]])
    def sample(q):
        xy,i,w=raster(q,f,M,(10,10))
        use=(xy==[3,3]).all(1)
        return pixels(q,f[i[use]],M,xy[use],w[use],attr)
    v,g=sample(p)
    for k,h in enumerate(np.eye(9).reshape(9,3,3)*1e-5):
        np.testing.assert_allclose((sample(p+h)[0]-sample(p-h)[0])/2e-5,g.flat[k],atol=1e-7)
    xy,i,w=raster(np.vstack([p,p+[0,0,1]]),np.vstack([f+3,f]),M,(10,10))
    assert i[(xy==3).all(1)].item()==1
a,b,n=curve_samples(p[:,:2],p[:,:2]+1)
assert np.allclose(b-a,1) and np.allclose(np.linalg.norm(n,axis=1),1)
R=strain_matrix(np.eye(3),np.array([[0,1],[1,2]]),[1,2])
assert np.allclose(R@np.ones(3),0) and R[2,2]>R[0,0]

# Occluded geometry never inherits labels from the nearer sheet. Ignored
# pixels abstain and a lower-confidence view contributes proportionally.
labels=np.full((10,10),3,dtype=np.uint8)
two=np.vstack([p,p+[0,0,1]])
for r in [0.,.2]:
    camera=np.array([[1.,0,0,0],[0,1.,0,0],[0,0,r,1.]])
    fused=surface_labels(two,np.vstack([f+3,f]),[
        (camera,labels,1.),(camera,labels+1,.5),(camera,labels+2,1.)],[3,4])
    np.testing.assert_allclose(fused['probability'][:3],np.tile([2/3,1/3],(3,1)))
    assert (fused['views'][:3]==2).all() and not fused['support'][3:].any()
    blocked=surface_labels(two,np.vstack([f+3,f[:,::-1]]),
        [(camera,labels,1.)],[3],front_sign=1)
    assert not blocked['support'].any()
    front=surface_labels(two,np.vstack([f+3,f]),
        [(camera,labels,1.)],[3],front_sign=1)
    np.testing.assert_allclose(front['support'][:3],1.)
labels[:]=0
labels[3:7,2:6]=1
labels[0,7]=1
np.testing.assert_array_equal(label_spans(labels,[1]),[[i,3,6] for i in range(2,6)])
assert label_spans(labels,[2]).shape==(0,3)
