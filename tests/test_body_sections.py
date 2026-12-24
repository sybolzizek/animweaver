from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from operators.body_sections import trunk_map

def test_transform():
    a=np.array([[0,0,0,1],[0,.1,1,2],[0,.2,2,1],[0,.15,3,1]])
    p=np.random.default_rng(33).normal(size=(400,3))
    t=np.array([1.,-.35,.34])
    b=a*1.3
    b[:,:3]+=t
    np.testing.assert_allclose(trunk_map(p,a,b),p*1.3+t,atol=1e-7)
    np.testing.assert_allclose(trunk_map(a[:,:3],a,b),b[:,:3])
    for v in ([1.,1.,0.,1.],[1.]):
        try:trunk_map(p,a,b,depth=v)
        except ValueError:continue
        raise AssertionError('bad depth')
def test_frames():
    from operators.body_sections import transfer_frames
    p=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],float)
    R=np.array([[0,0,1],[0,1,0],[-1,0,0]])
    edges=[[0,1],[1,2],[2,3],[3,0]]
    frames=transfer_frames(p,p@R.T+3,edges)
    np.testing.assert_allclose(frames,np.broadcast_to(R,frames.shape),atol=1e-7)
    try:transfer_frames(p,p,edges[:2])
    except ValueError:pass
    else:raise AssertionError('expected invalid local frames')

if __name__=='__main__':
    test_frames()
    test_transform()
    print('PASS section mapping')
