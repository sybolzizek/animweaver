from pathlib import Path
import numpy as np,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from operators.reference_volume import View,transverse_spans,rounded_field
def test_envelope():
    m=np.zeros((16,20),bool);m[2:12,4:17]=True
    a=View(m,[[-1,0,0,19],[0,2,0,0]])
    x=np.arange(4,14)
    w,domain=transverse_spans(a,x,axis=0,transverse=1)
    assert np.allclose(w,[.75,5.75]) and domain==(3,15)
    f=rounded_field(x,w,w)
    assert f(np.array([6,3.25,3.25]))<0 and f(np.array([6,.75,.75]))>0
    assert abs(f(np.array([6,3.25,5.75])))<1e-8
    with np.testing.assert_raises(ValueError):rounded_field(x,w[:,::-1],w)
if __name__=='__main__':
    test_envelope()
    print('envelope ok')
