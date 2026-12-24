"""Numerical coverage without a Blender process."""
import numpy as np
import pytest
from operators.guide_inertia import gather, solve
from operators.strike_response import clock


def take():
    t = np.linspace(0., 1., 45)
    u = np.linspace(0., 1., 53)
    p = np.stack((.05*u**2, -.04*u, 1.-.6*u), axis=-1)[None,None,:,:]
    return p + np.stack((.35*np.sin(t*6)**2,t*.075,np.zeros_like(t)),axis=1)[:,None,None,:]


def test_no_lag_on_static():
    p = np.repeat(take()[:1], 12, axis=0)
    assert np.allclose(solve(p), 0.)


def test_guide_arc_and_lock():
    p = take()
    d = solve(p)
    assert np.allclose(d[:,:,:10], 0.)
    assert np.linalg.norm(d[:,:,-1],axis=-1).max() > .04
    def arc(q): return np.linalg.norm(np.diff(q,axis=2),axis=3)
    assert np.allclose(arc(p),arc(p+d),atol=1e-8)
    assert np.allclose(solve(2*p),d*2)


def test_partial_contact():
    p = np.repeat(take()[:1],15,axis=0)
    a=np.zeros((15,3))
    axis=a+[0.,1.,0.]
    d=solve(p, support=(a,axis,np.full(15,.067)))
    assert d[:,:,-1,1].min()>.084
    assert np.allclose(d[:,:,0],0.)
    with pytest.raises(ValueError):solve(p,support=(a,a,np.zeros(15)))


def test_lanes():
    p=take()[0]+np.eye(3)[0]*np.linspace(-1,1,30)[:,None,None]
    g,idx=gather(p,5)
    assert g.shape==(5,53,3)
    assert len(np.unique(idx))==5
    assert np.all(np.abs(g[idx,:,:]-p)<.45)
    with pytest.raises(ValueError):gather(p,0)
    with pytest.raises(ValueError):solve(p[0])


def test_ordered_beats():
    source=[(1,1),(3,1.5),(4,4),(10,10)]
    t=np.linspace(1,10,181)
    v=clock(t,source)
    assert np.all(np.diff(v)>0)
    assert np.allclose(clock([1,3,4,10],source),[1,1.5,4,10])
    with pytest.raises(ValueError):clock(t,source[::-1])

