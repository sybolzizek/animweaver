import numpy as np
from operators.surface_edit.bundle import camera_matrix, bundle_fit
from operators.surface_edit.projection import project_camera


def test_bundle():
    rng = np.random.default_rng(7)
    p = rng.uniform(-50,50,(100,3))
    seed = np.array([[2.,0,0,200],[0,-2.,0,120],[0,0,0,1]])
    c = np.array([200,120])
    np.testing.assert_allclose(camera_matrix(3*seed,c,np.zeros(7)),seed)
    tilted = seed.copy()
    tilted[2,2] = 1/900
    with np.testing.assert_raises(ValueError):
        camera_matrix(tilted,c,np.zeros(7))
    basis = rng.normal(size=(100,3,1))
    cams = [camera_matrix(seed,c,np.array([0.,yaw,0.,0.,2.,0.,1/d]))
            for yaw,d in [(.04,800),(-.08,1200)]]
    y = np.stack([project_camera(p+basis[:,:,0],m)[0] for m in cams])
    w = np.ones_like(y)
    w[0,0] = 0
    y[0,0] = np.nan
    args = (p,[seed]*2,[c]*2,y,w,[basis])
    m,k = bundle_fit(*args,distance=1000,pixel_sigma=.2)[-1]
    assert abs(k[0]-1)<.01
    assert np.allclose(1/np.linalg.norm(m[:,2,:3],axis=1),[800,1200],rtol=.01)
    assert not bundle_fit(*args,distance=1000,perspective=False)[-1][0][:,2,:3].any()


if __name__ == '__main__':
    test_bundle()

def test_dynamic_outline():
    from scipy.spatial import ConvexHull
    p = np.array([[1.,0,0],[-1.,0,0],[0,1.,0],[0,-1.,0],[0,0,1.],[0,0,-1.]])
    m = np.array([[40.,0,0,100],[0,-40.,0,100],[0,0,0,1.]])
    basis = np.zeros((6,3,1))
    basis[:2,0,0] = p[:2,0]*.1
    fixed = p[2:]
    uv = project_camera(fixed,m)[0]
    target = np.array([[122.,80],[78.,80],[122.,120],[78.,120]])
    faces = ConvexHull(p).simplices.copy()
    reverse = np.linalg.det(p[faces]) < 0
    faces[reverse] = faces[reverse,::-1]
    spec = (0,p,faces,basis,target,1.,None)
    h = bundle_fit(fixed,[m],[[100,100]],[uv],1.,[basis[2:]],distance=20,
                   contours=[spec],rounds=3,perspective=False,pixel_sigma=.1)
    assert len(h)==5 and abs(h[-1][1][0]-1)<.05
    masked = (0,p,faces,basis,np.vstack([target,[np.nan,np.nan]]),[1,1,1,1,0],None)
    masked_fit = bundle_fit(fixed,[m],[[100,100]],[uv],1.,[basis[2:]],distance=20,
                            contours=[masked],rounds=3,perspective=False,pixel_sigma=.1)
    np.testing.assert_allclose(masked_fit[-1][1], h[-1][1])


if __name__ == '__main__':
    test_dynamic_outline()

