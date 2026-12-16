"""Compare matched face crops only. Scores are relative, not probabilities."""
import cv2
import numpy as np


def aligned_crop(rgb, points):
    dst = np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],
                    [41.5493,92.3655],[70.7299,92.2041]])
    m,_ = cv2.estimateAffinePartial2D(np.asarray(points,float),dst,method=cv2.LMEDS)
    if m is None or not np.isfinite(m).all():
        raise ValueError('invalid alignment')
    return cv2.warpAffine(rgb,m,(112,112)),cv2.warpAffine(
        np.ones(rgb.shape[:2],np.uint8),m,(112,112)).astype(bool)


def score_views(model, crops):
    """Use shared support. Rows are nuisance probes, columns are candidates."""
    mask = np.logical_and.reduce([c[1] for c in crops])
    if not mask.any():
        raise ValueError('no common support')
    rows = {}
    for label,dx,gamma in [('base',0,1.),('left',-1,1.),('right',1,1.),
                           ('light',0,.8),('dark',0,1.2)]:
        vectors = []
        for im,_ in crops:
            rgb = np.where(mask[...,None],im,0)
            rgb = np.uint8(255*(rgb/255.)**gamma)
            rgb = cv2.warpAffine(rgb,np.float32([[1,0,dx],[0,1,0]]),(112,112))
            v = model.feature(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)).flatten()
            norm = np.linalg.norm(v)
            if not np.isfinite(norm) or norm == 0:
                raise ValueError('invalid feature')
            vectors.append(v/norm)
        rows[label] = np.asarray(vectors[1:])@vectors[0]
    return rows,float(mask.mean())


def rank_consistent(scores):
    """Views x perturbations x candidates. Column zero is the unchanged model."""
    a = np.asarray(scores, float)
    if a.ndim != 3 or not all(a.shape) or not np.isfinite(a).all():
        raise ValueError('expected finite view scores')
    delta = a-a[:,:,:1]
    low = np.quantile(delta,.25,axis=1)
    return np.argsort(-low.min(0),kind='stable'), low
