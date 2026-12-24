from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from operators.rain_groom import comb_sections
from operators.tailored_surface import tension_panel
def test_panels():
    z,a=np.meshgrid(np.linspace(0,1,151),np.arange(64)*np.pi/32,indexing='ij')
    r=.15+.01*np.cos(7*a+112*z)
    x=np.stack([r*np.sin(a),-r*np.cos(a),z],axis=2)
    p=tension_panel(x,[(.5,0,.4,.02,.015,.007)])
    assert np.max(abs(p[:,:,2]-z))==0
    assert abs(p[75,0,1]+.157)<1e-6
    assert np.max(abs(np.linalg.norm(p[:40,:,:2],axis=2)-.15))<1e-6

def test_comb():
    g=np.arange(30).reshape(2,5,3)
    p,r=comb_sections(g,50,12,.003,.001)
    assert p.shape==(50,32,3) and np.isfinite(p).all()
    assert np.all(np.diff(r)<0)
if __name__=='__main__':
    test_panels()
    test_comb()
    print('PASS')
