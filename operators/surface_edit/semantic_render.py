"""Semantic point splatting and local dense RootSIFT observations."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from .projection import project_camera
from .triangle_feedback import raster


def surface_labels(points, faces, views, classes, *, stride=1, front_sign=None):
    """Fuse visible pixel labels onto a mesh. Each view is (P, labels, confidence).

    Classes are explicit integer IDs. Other labels abstain, even if high
    confidence. Each camera contributes at most one vote per vertex.
    With consistent winding, front_sign selects the signed projected area
    of front faces. Discard back hits after visibility to avoid see-through.
    """
    p, f = np.asarray(points, float), np.asarray(faces)
    if front_sign not in (None, -1, 1):
        raise ValueError("expected positive or negative projected winding")
    keys = np.asarray(classes)
    if (keys.ndim != 1 or not len(keys) or keys.dtype.kind not in 'iu'
            or len(np.unique(keys)) != len(keys) or not isinstance(stride, int) or stride < 1):
        raise ValueError("expected distinct class ids and positive integer stride")
    votes = np.zeros((len(p), len(keys)))
    count = np.zeros(len(p), int)
    for camera, labels, confidence in views:
        labels = np.asarray(labels)
        w = np.broadcast_to(np.asarray(confidence, float), labels.shape)
        if (labels.ndim != 2 or labels.dtype.kind not in 'iu' or not np.isfinite(w).all()
                or (w < 0).any() or (w > 1).any()):
            raise ValueError("expected integer label plane and confidence in [0,1]")
        xy, tri, bary = raster(p, f, np.asarray(camera, float), labels.shape, stride)
        if front_sign is not None:
            a, b, c = project_camera(p, camera)[0][f].transpose(1, 0, 2)
            u, v = b - a, c - a
            front = (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) * front_sign > 0
            keep = front[tri]
            xy, tri, bary = xy[keep], tri[keep], bary[keep]
        x, y = xy.T
        ids = f[tri].ravel()
        mass = np.maximum(bary, 0)
        coverage = np.bincount(ids, mass.ravel(), minlength=len(p))
        local = np.zeros_like(votes)
        for j, key in enumerate(keys):
            use = labels[y, x] == key
            local[:, j] = np.bincount(f[tri[use]].ravel(),
                (mass[use] * w[y[use], x[use], None]).ravel(), minlength=len(p))
        count += local.sum(1) > 0
        votes += local / np.maximum(coverage[:, None], 1e-12)
    total = votes.sum(1)
    return dict(probability=votes / np.maximum(total[:, None], 1e-12),
                support=total, views=count, classes=keys)


def label_spans(labels, classes):
    """Column, top and bottom pixel centres of the largest connected component.

    Use separate calls for separate anatomical sides. Missing columns are
    omitted. An absent region returns an empty (0, 3) array.
    """
    from scipy.ndimage import label
    if np.ndim(labels) != 2:
        raise ValueError("expected one label plane")
    marks, n = label(np.isin(labels, classes), structure=np.ones((3,3)))
    if not n:
        return np.empty((0,3), int)
    y, x = np.nonzero(marks == 1 + np.bincount(marks.ravel())[1:].argmax())
    columns, index = np.unique(x, return_inverse=True)
    top = np.full(len(columns), marks.shape[0])
    bottom = np.zeros(len(columns), int)
    np.minimum.at(top, index, y)
    np.maximum.at(bottom, index, y)
    return np.column_stack((columns, top, bottom))


def paired_spans(labels, upper, lower, *, max_gap=2, sigma=2., min_width=1.):
    """Return separate continuous runs of (x, seam y, upper width, lower width).

    Image y increases down. Only use adjacent regions in the same column.
    Missing or occluded spans split the stroke before smoothing. Widths
    include the half pixel at the outer border. No observations yields [].
    """
    from scipy.ndimage import gaussian_filter1d
    if (not np.isfinite([max_gap, sigma, min_width]).all()
            or max_gap < 0 or sigma < 0 or min_width <= 0):
        raise ValueError("invalid span tolerances")
    a, b = (label_spans(labels, classes) for classes in (upper, lower))
    x, i, j = np.intersect1d(a[:, 0], b[:, 0], return_indices=True)
    gap = b[j, 1] - a[i, 2] - 1
    keep = (gap >= 0) & (gap <= max_gap)
    seam = (a[i, 2] + b[j, 1]) * .5
    samples = np.column_stack((x, seam, seam - a[i, 1] + .5,
                               b[j, 2] - seam + .5))[keep]
    result = []
    for run in np.split(samples, np.flatnonzero(np.diff(samples[:, 0]) != 1) + 1):
        if len(run) < 2:
            continue
        if sigma:
            run[:, 1:] = gaussian_filter1d(run[:, 1:], sigma, axis=0, mode="nearest")
        run[:, 2:] = np.maximum(min_width, run[:, 2:])
        result.append(run)
    return result


def dense_pairs(source, target, start, goal, labels, *, stride=5, radius=14):
    """Match a regular descriptor field inside corresponding semantic cells."""
    import cv2 as cv
    sift = cv.SIFT_create()
    def field(im, seeds):
        y,x = np.mgrid[10:im.shape[0]-10:stride,10:im.shape[1]-10:stride]
        uv = np.column_stack((x.ravel(),y.ravel()))
        dist, ix = cKDTree(seeds).query(uv)
        keep = dist < radius
        uv,ix = uv[keep],ix[keep]
        if not len(ix):
            raise ValueError('no descriptor samples near anchors')
        _, desc = sift.compute(im,[cv.KeyPoint(float(u),float(v),6,0) for u,v in uv])
        desc = np.sqrt(desc / np.maximum(desc.sum(1,keepdims=True),1))
        return uv,ix,desc
    a,ia,da = field(source,start)
    b,ib,db = field(target,goal)
    labels = np.asarray(labels)
    predicted = a + (goal-start)[ia]
    # Include coincident samples, including identical input views.
    pairs = cKDTree(predicted).sparse_distance_matrix(cKDTree(b),radius,output_type='coo_matrix')
    i,j = pairs.row,pairs.col
    same = labels[ia[i]] == labels[ib[j]]
    i,j = i[same],j[same]
    cost = ((da[i]-db[j])**2).sum(1)+.10*(pairs.data[same]/radius)**2
    def best(idx):
        order = cost.argsort()
        return order[np.unique(idx[order],return_index=True)[1]]
    k = np.intersect1d(best(i),best(j))
    k = k[cost[k]<.38]
    return a[i[k]],b[j[k]],labels[ia[i[k]]],np.exp(-5*cost[k])


def render_loss(points, camera, target, weights, sigma):
    """Integrated squared error of unit L2 Gaussian landmark images.

    Separate channel per correspondence. Analytic pixel integral, fixed visibility.
    """
    if sigma <= 0 or np.any(weights<0) or weights.sum()<=0:
        raise ValueError('invalid radius or weights')
    uv,J = project_camera(points,camera)
    r = uv-target
    k = np.exp(-np.sum(r*r,axis=1)/(4*sigma*sigma))
    w = weights/weights.sum()
    g = np.einsum('ni,nij->nj',r,J)*(w*k)[:,None]/(2*sigma*sigma)
    return w@(1-k),g


def fit_splats(points, basis, views, *, scales=(14,6), limit=4, penalty=.0002, mirror=None):
    """Optimize shared deformation coefficients across camera-specific splat renders."""
    if not views or not scales or limit<=0:
        raise ValueError('need views, scales and positive bounds')
    coeff = np.zeros((basis.shape[1],3))
    # Mirror pairs refer to control coefficients, not absolute mesh coordinates.
    # Preserve pre-existing asymmetry while penalizing asymmetric corrections.
    if mirror is not None:
        pairs, axis, strength = mirror
        left,right=np.asarray(pairs,dtype=int).T
        if axis not in (0,1,2) or strength<0 or np.any(np.asarray(pairs)<0):
            raise ValueError("invalid reflection constraints")
        signs=np.ones(3)
        signs[axis]=-1
    history=[]
    for sigma in scales:
        def objective(flat):
            c=flat.reshape(coeff.shape)
            q=points+basis@c
            loss,grad=0.,np.zeros_like(q)
            for ids,m,goal,w in views:
                value,g=render_loss(q[ids],m,goal,w,sigma)
                np.add.at(grad,ids,g)
                loss+=value
            dc=basis.T@grad
            if mirror is not None:
                diff=c[left]-signs*c[right]
                loss+=strength*np.sum(diff**2)
                np.add.at(dc,left,2*strength*diff)
                np.add.at(dc,right,-2*strength*diff*signs)
            return loss+penalty*(flat@flat),dc.ravel()+2*penalty*flat
        result=minimize(objective,coeff.ravel(),jac=True,method='L-BFGS-B',
                        bounds=[(-limit,limit)]*coeff.size,options={'maxiter':60})
        if not np.isfinite(result.fun) or result.fun>objective(coeff.ravel())[0]:
            raise ArithmeticError('invalid fit')
        coeff=result.x.reshape(coeff.shape)
        history.append((sigma,float(result.fun),result.message))
    return coeff,history

# Sparse MediaPipe mesh seed groups. Not pixel segmentation.
FACE_SEEDS=dict(brow=[46,53,52,65,55,285,295,282,283,276,9,107,336],
 eye=[33,133,159,145,263,362,386,374],nose=[6,197,195,5,4,1,2,98,327,129,358,49,279,64,294],
 lip=[61,291,0,17,13,14,37,267,84,314,78,308],
 chin=[152,148,377,176,400,175,199,18],cheek=[50,280,101,330,205,425,123,352,187,411])
