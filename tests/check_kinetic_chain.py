from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from operators.kinetic_chain import distributed_pose,normal_impulse,recoil

def test_impact():
    va,vb=np.array([[4.,1,0],[-1.,0,0]])
    a,b=normal_impulse(va,vb,[3,0,0],[10.,25.],.2)
    np.testing.assert_allclose(a+b,0)
    np.testing.assert_allclose((va+a/10-vb-b/25),[-1,1,0])
    np.testing.assert_allclose(normal_impulse(vb,va,[1,0,0],[10.,25.]),0)
    t=recoil(a,10,[-1,0,.01,.1,.5],10)
    assert not t[:2].any() and t[3,0]<min(t[2,0],t[4,0])<0
    for n,m in (([0,0,0],[1,2]),([1,0,0],[1,-2])):
        try:normal_impulse(va,vb,n,m)
        except ValueError:continue
        raise AssertionError('invalid contact accepted')

def test_spine():
    up=np.eye(3)
    left=np.array([[0,0,-1],[0,1,0],[1,0,0]])
    anchors=distributed_pose([1,2,3],[[0,0,0],[0,0,.25],[0,0,.75]],[up,left,up])
    np.testing.assert_allclose(anchors,[[1,2,3],[1,2,3.25],[.5,2,3.25]])

if __name__=='__main__':
    test_impact()
    test_spine()
