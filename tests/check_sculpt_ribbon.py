import numpy as np
from operators.surface_edit.tissue import sculpt_ribbon
a=[[0,0,0,2],[1,1,1,2],[2,0,0,2]]
b=[[-1,0,0,0],[0,1,-1,2],[1,0,0,0]]
p=[[1,1,1],[1,1,3],[0,0,0],[1,0,1],[2,0,0],[1,2,1]]
d=sculpt_ribbon(p,a,b)
assert np.allclose(d[0],b[1][1:]) and not d[1:].any()
assert not sculpt_ribbon([[4,1,1]],a,b).any()
from operators.surface_edit.tissue import ribbon_modes
from operators.surface_edit.bundle import bundle_fit
from operators.surface_edit.projection import project_camera
x,y=np.meshgrid(np.linspace(.1,1.9,14),np.linspace(-.5,1.6,20))
points=np.c_[x.ravel(),y.ravel(),np.ones(x.size)]
modes=ribbon_modes(points,a,b,shift=.2,tilt=.2)
assert np.allclose(modes[:,:,0],sculpt_ribbon(points,a,b))
seed=np.array([[10.,0,0,120],[0,-10.,0,100],[0,0,0,1.]])
k=np.array([.6,.2,-.35,.4])
target=project_camera(points+modes@k,seed)[0]
_,fit=bundle_fit(points,[seed],[[120,100]],[target],1.,[modes],distance=100,pixel_sigma=.1,perspective=False)[-1]
assert np.allclose(fit,k,atol=.01),fit

from operators.surface_edit.semantic_render import paired_spans
labels = np.zeros((13, 10), int)
labels[1:5] = 1
labels[5:12] = 2
labels[4:8, 3:5] = 0
runs = paired_spans(labels, [1], [2], max_gap=1)
assert [len(run) for run in runs] == [3, 5]
assert np.allclose(runs[0][:, 1:], [4.5, 4, 7])
assert not paired_spans(labels, [2], [1])
assert not paired_spans(labels, [1], [9])
path = [[0, 0, 0, 4], [1, 0, 0, 4], [2, 0, 0, 4]]
profile = [[-2,0,0,0],[-1,0,0,-1],[0,0,0,0],[1,0,0,1],[2,0,0,0]]
widths = [[1,2],[4,7],[3,1]]
samples = np.array([[1,t,0] for t in [-4,-1e-5,0,1e-5,7]])
dz = sculpt_ribbon(samples, path, profile, widths=widths)[:, 2]
assert np.allclose(dz[[0,2,4]], [-1,0,1])
assert np.allclose(np.diff(dz[1:4])/1e-5, 2/11, atol=1e-5)
assert np.allclose(ribbon_modes(samples,path,profile,widths=widths)[:,2,0], dz)
for bad in (widths[:2], np.zeros((3,2)), np.full((3,2),np.nan)):
    with np.testing.assert_raises(ValueError):
        sculpt_ribbon(samples,path,profile,widths=bad)

# Freeze the registered front view, including under perspective.
from operators.surface_edit.projection import locked_view_rays
for inverse_distance in [0., .04]:
    camera = seed.copy()
    camera[2,2] = inverse_distance
    rays = locked_view_rays(points, camera, toward=[0,0,1])
    assert (rays[:,2]>0).all() and np.allclose(np.linalg.norm(rays,axis=1),1)
    raised = points + rays * modes[:,2,0,None]
    assert np.allclose(project_camera(raised,camera)[0], project_camera(points,camera)[0])
with np.testing.assert_raises(ValueError):
    locked_view_rays(points,seed,toward=[1,0,0])
with np.testing.assert_raises(ValueError):
    locked_view_rays(points,seed[[0,0,2]],toward=[0,0,1])
