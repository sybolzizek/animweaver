"""Multi-camera feature tracking and mesh-domain displacement regularization."""
import numpy as np
from .dense import consistent_flow, fuse_vertices
from .projection import project_camera


def split_light(gray, radius=12):
    """Approximate smooth illumination in log space. Residual retains sharp shadows."""
    import cv2
    if radius <= 0 or gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("need grayscale bytes and positive radius")
    log = np.log(gray.astype("f") + 4)
    light = cv2.GaussianBlur(log, (0, 0), radius)
    return log - light, light


def match_views(points, views, *, tolerance=3, travel=24, damping=.03):
    """Each view provides camera, registered render/reference, vertex visibility."""
    import cv2 as cv
    observations = []
    for camera, source, target, visibility in views:
        def features(im):
            r, _ = split_light(im)
            energy = cv.GaussianBlur(r*r, (0, 0), 9)
            return np.clip(128 + 49*r/np.sqrt(.006+energy), 0, 255).astype('uint8')
        a, b = features(source), features(target)
        flow, conf = consistent_flow(a, b, cycle=3, blur=2)
        y, x = np.indices(a.shape, dtype='f')
        warped = cv.remap(b, x+flow[...,0], y+flow[...,1], cv.INTER_LINEAR)
        mismatch = cv.GaussianBlur((a.astype('f')-warped)**2, (0,0), 4)
        conf *= np.clip(cv.cornerMinEigenVal(a, 13)/.00025, 0, 1)/(1+mismatch/1600)
        uv, _ = project_camera(points, camera)
        # OpenCV remap limits either output dimension to 32766.
        def chunks(field):
            return np.concatenate([cv.remap(field.astype('f'), q.astype('f')[:,None,:],
                                   None, cv.INTER_LINEAR).reshape(len(q), -1)
                                   for q in np.array_split(uv, len(uv)//30000+1)])
        d = chunks(flow)
        w = chunks(conf).ravel()*visibility*(np.linalg.norm(d,axis=1)<travel)
        observations.append((camera,d,w))
    return fuse_vertices(points, observations, tolerance=tolerance, damping=damping)


def continuous_offsets(edges, offsets, weights, *, tension=6., bending=12., anchor=.03):
    """Fit XYZ displacements with membrane and squared graph Laplacian penalties."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve
    n = len(offsets)
    w = np.asarray(weights,float)
    if w.shape != (n,) or np.any(w<0) or anchor<=0 or min(tension,bending)<0:
        raise ValueError("invalid constraints")
    i,j = np.asarray(edges).T
    a = coo_matrix((np.ones(len(i)),(i,j)),shape=(n,n)).tocsr()
    a = a+a.T
    lap = diags(np.asarray(a.sum(1)).ravel())-a
    system = diags(w+anchor)+tension*lap+bending*(lap.T@lap)
    return spsolve(system.tocsc(),w[:,None]*offsets)

