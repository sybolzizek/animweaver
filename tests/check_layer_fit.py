import numpy as np
from operators.surface_edit.layer_fit import fit_layers, follow


def test_layers():
    cams = np.array([[[1,0,0],[0,1,0]],[[0,0,-1],[0,1,0]]])
    delta = np.array([[[3.,2.]], [[-4.,np.nan]]])
    x,r = fit_layers(cams,delta,1.,[np.eye(3)[None]],damping=1e-8)
    assert np.allclose(x[0],[3,2,4])
    assert np.nanmax(abs(r)) < 1e-6
    f = follow(np.ones((3,3)),[[1,0],[0,0],[1,1]],np.array([[2]*3,[4]*3]))
    assert np.allclose(f,[[2]*3,[1]*3,[3]*3])


if __name__ == "__main__":
    test_layers()
