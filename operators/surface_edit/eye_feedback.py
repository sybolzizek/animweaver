"""Eye-local appearance and geometry using MediaPipe's 478 point layout."""
import numpy as np
import cv2


def eye_features(rgb, landmarks, side):
    ids = ([33,160,159,158,133,153,145,144,468,469,471],
           [362,385,386,387,263,373,374,380,473,474,476])[side]
    q = np.asarray(landmarks,float)[ids,:2]
    axis = q[4]-q[0]
    width = np.linalg.norm(axis)
    if not np.isfinite(q).all() or width < 5:
        raise ValueError("unreliable eye landmarks")
    # Keep image vertical to retain lid tilt. Normalize by canthal distance.
    center = (q[4]+q[0])/2
    uv = (q-center)/width
    diameter = np.linalg.norm(uv[9]-uv[10])
    gap = uv[6,1]-uv[2,1]
    if diameter < .05 or gap <= 0:
        raise ValueError("invalid iris or aperture")
    # Vertical overlap proxy, not a segmentation of the visible iris area.
    visible = np.clip((min(uv[6,1],uv[8,1]+diameter/2)-
                       max(uv[2,1],uv[8,1]-diameter/2))/diameter,0,1)
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    mat = np.column_stack((np.eye(2)*64/width,[40,24]-center*64/width))
    patch = cv2.warpAffine(gray,mat,(80,48)).astype('f')
    patch = cv2.GaussianBlur(patch,(7,7),1.5)
    patch = (patch-patch.mean())/max(patch.std(),2.)
    grad = np.stack(np.gradient(patch))
    return np.r_[gap,visible,diameter,uv[:9].ravel()],patch,grad


def eye_error(ref, candidate):
    a,b,c = ref
    x,y,z = candidate
    return np.array([abs(a[0]-x[0]), abs(a[1]-x[1]),
                     np.sqrt(np.mean((a[2:]-x[2:])**2)),
                     np.mean(abs(b-y)),np.mean(abs(c-z))])


def rank_eyes(errors, gaps, identity):
    """View x candidate x metric. Candidate zero is the control."""
    e,g,s = map(np.asarray,(errors,gaps,identity))
    if e.shape != (*s.shape,5) or g.shape != s.shape or not np.isfinite(e).all():
        raise ValueError("inconsistent eye measurements")
    cost = e @ [3.,.35,3.,.22,.8] - .15*s
    valid = ((g>=g[:,:1]) & (e[:,:,0]<=e[:,:1,0]+.005)
             & (e[:,:,2]<=e[:,:1,2]+.015)).all(0)
    loss = cost-cost[:,:1]
    return np.argsort(np.where(valid,loss.mean(0)+loss.max(0)*.5,np.inf),kind='stable')
