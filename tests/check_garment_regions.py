from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.garment_regions import surface_regions, diffuse_region

def test_layers():
    # Two nearly coincident panels joined only above the cut, and a loose vertex.
    v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,.001],[1,0,.001],[0,1,.001],[0,0,2],[1,0,2],[3,0,0]])
    groups,g=surface_regions(v,[[0,1,2],[3,4,5],[1,6,7],[4,6,7]],v[:,2]<1)
    assert {tuple(x) for x in groups}=={(0,1,2),(3,4,5),(8,)}
    pins=np.array([True,False,False,True,False,False,True,True,False])
    w=diffuse_region(g,[1,0,0,0,0,0,0,0,.3],iterations=10,fixed=pins)
    assert w[0]==1 and 0<w[1]<1 and w[8]==.3
    np.testing.assert_array_equal(w[3:8],0)
    np.testing.assert_allclose(diffuse_region(g,np.full(9,.6),iterations=12,fixed=pins),.6)

if __name__=='__main__':
    test_layers()
