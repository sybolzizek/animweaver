from pathlib import Path
import numpy as np,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from operators.rigify_fit import split_weights,footwear_weights

def test_boot():
    ankle=np.array([.17,-.03,.084]);ball=ankle+[0,-.12,-.055]
    markers=np.array([[0,0,.103],[0,-.121,.109],[0,0,-.083],[0,-.12,-.081],[0,-.16,-.08]])
    expected=np.array([[1,0,0],[1,0,0],[0,1,0],[0,.5,.5],[0,0,1]])
    for yaw in (0.,.49,-1.2):
        c,s=np.cos(yaw),np.sin(yaw)
        R=np.array([[c,-s,0],[s,c,0],[0,0,1]])
        w=footwear_weights((ankle+markers)@R.T,R@ankle,R@ball,collar=(.014,.074),toe_width=.012)
        np.testing.assert_allclose(w,expected,atol=1e-9)
        np.testing.assert_allclose(w.sum(1),1)
    np.testing.assert_allclose(split_weights(np.array([ankle,(ankle+ball)/2,ball]),ankle,ball),[0,.5,1])
if __name__=='__main__':test_boot()
