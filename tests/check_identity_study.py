"""Numerical support checks for the neutral study. Does not replace visual review."""
from pathlib import Path
import json,sys
import numpy as np

def check(folder):
    a=np.load(folder/'observations.npz')
    src=Path(json.loads((folder/'inputs.json').read_text())['archive'])
    m=np.load(src/'mesh.npz')
    regions=np.load(src/'atlas.npz')
    assert np.array_equal(a['source'],m['vertices'])
    dx=a['fit']-a['source']
    assert np.max(np.abs(dx@a['front'][:,:3].T))<1.e-6
    assert np.linalg.norm(dx)>1.e-5
    for tag in ['lids','lips','ears','scalp','eyeballs']:
        assert np.all(dx[regions[tag]]==0),tag
    for k in ['density','gain']:
        v=a[k]
        assert np.isfinite(v).all() and v.min()>=0 and v.max()<=1.00001,k
    assert np.all(np.isfinite(a['comb']))
    print('Original archive, protected regions and projection verified')

if __name__=='__main__':check(Path(sys.argv[1]))

