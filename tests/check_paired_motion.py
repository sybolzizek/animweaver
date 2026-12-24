from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from operators.paired_motion import flight,plant_height,shared_anchor
from operators.stance import pivot

def test_pair():
    offsets=[[0,0,0],[.1,0,0]]
    p,e=shared_anchor([.9,0,0],[[0,0,0],[1,0,0]],[.5,.5],offsets)
    np.testing.assert_allclose(p,[.5,0,0])
    assert max(e)<1e-6
    _,err=shared_anchor([0,0,0],[[0,0,0],[2,0,0]],[.4,.4],offsets)
    np.testing.assert_allclose(err,[.55,.55])
    assert np.isclose(plant_height([0,0,1],[[0,0,0]],[[.6,0,0]],[1]),.8)
    np.testing.assert_allclose(pivot([1,0,1],[1,0,0],[[0,0,1],[0,1,0],[-1,0,0]]),[2,0,0])
    np.testing.assert_allclose([flight(1,.8,u,.6) for u in [0,.5,1]],[1,1.34145,.8])

if __name__=='__main__':test_pair()
