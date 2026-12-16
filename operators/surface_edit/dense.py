"""Optional OpenCV observations on existing topology, in calibrated pixel units."""

import numpy as np
from .projection import project_camera, landmark_offsets


def track_vertices(
    points, camera, source, target, visible, *, radius=5, cycle=0.8, travel=8
):
    """Track projected points between registered uint8 grayscale images."""
    import cv2 as cv

    uv, _ = project_camera(points, camera)
    if (
        source.ndim != 2
        or source.shape != target.shape
        or source.dtype != np.uint8
        or target.dtype != np.uint8
    ):
        raise ValueError("expected matched grayscale uint8 images")
    if np.shape(visible) != (len(uv),) or radius < 2 or cycle <= 0 or travel <= 0:
        raise ValueError("invalid mask or thresholds")

    def inside(q):
        return (
            (q >= radius + 1) & (q < np.array(source.shape[::-1]) - radius - 1)
        ).all(1)

    ids = np.flatnonzero(inside(uv) & np.asarray(visible, bool))
    weight = np.zeros(len(uv))
    delta = np.zeros_like(uv)
    if not ids.size:
        return camera, delta, weight

    def normalize(im):
        f = im.astype(np.float32)
        mean = cv.GaussianBlur(f, (0, 0), 4)
        return np.clip((f - mean) * 2 + 128, 0, 255).astype("uint8")

    a, b = map(normalize, (source, target))
    start = uv[ids].astype("f")

    def flow(i, j, q):
        return cv.calcOpticalFlowPyrLK(
            i,
            j,
            q,
            None,
            winSize=(2 * radius + 1,) * 2,
            maxLevel=2,
            minEigThreshold=0.0002,
        )

    end, ok, _ = flow(a, b, start)
    idx = np.flatnonzero(
        ok.ravel() & inside(end) & (np.linalg.norm(end - start, axis=1) <= travel)
    )
    if not idx.size:
        return camera, delta, weight
    back, valid, _ = flow(b, a, end[idx])
    err = np.linalg.norm(back - start[idx], axis=1)
    use = valid.ravel().astype(bool) & (err < cycle)
    idx = idx[use]
    err = err[use]
    grid = (
        np.mgrid[-radius : radius + 1, -radius : radius + 1]
        .reshape(2, -1)[::-1]
        .T.astype("f")
    )
    for lo in range(0, len(idx), 2048):
        sel = idx[lo : lo + 2048]

        def patch(im, q):
            v = cv.remap(im, q[sel, None, :] + grid, None, cv.INTER_LINEAR).astype(
                float
            )
            return v - v.mean(1, keepdims=True)

        x, y = patch(a, start), patch(b, end)
        corr = (x * y).mean(1) / (x.std(1) * y.std(1) + 1e-8)
        good = (corr > 0.72) & (x.std(1) > 6) & (y.std(1) > 6)
        rows = ids[sel[good]]
        weight[rows] = corr[good] * (1 - (err[lo : lo + len(sel)][good] / cycle) ** 2)
        delta[rows] = (end - start)[sel[good]]
    return camera, delta, weight


def fuse_vertices(points, observations, *, tolerance=1.0, min_angle=15.0, damping=0.08):
    """Reject single-view, ill-conditioned and inconsistent estimates. No interpolation."""
    obs = list(observations)
    if len(obs) < 2 or not 0 < min_angle <= 90 or not tolerance > 0:
        raise ValueError("need multiple views and positive thresholds")
    uv = []
    rays = []
    weights = []
    for m, _, w in obs:
        q, j = project_camera(points, m)
        uv.append(q)
        r = np.cross(j[:, 0], j[:, 1])
        rays.append(r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12))
        weights.append(np.broadcast_to(w, (len(points),)))
    active = np.asarray(weights) > 0.05
    valid = np.zeros(len(points), bool)
    for i in range(len(obs)):
        for k in range(i):
            dot = np.abs((rays[i] * rays[k]).sum(1))
            valid |= (
                active[i]
                & active[k]
                & (dot <= np.cos(np.deg2rad(min_angle)) + 1e-10)
                & (dot < 1)
            )
    d = landmark_offsets(
        points,
        [(m, v, np.where(a & valid, w, 0)) for a, (m, v, w) in zip(active, obs)],
        damping=damping,
    )
    errors = []
    for (m, v, _), q, a in zip(obs, uv, active):
        pred, _ = project_camera(points + d, m)
        errors.append(np.where(a, np.linalg.norm(pred - q - v, axis=1), 0))
    worst = np.max(errors, axis=0)
    keep = valid & (worst <= tolerance)
    return dict(
        offset=np.where(keep[:, None], d, 0),
        accepted=keep,
        views=active.sum(0),
        error=np.where(valid, worst, np.nan),
    )


def patch_vertices(
    points, camera, source, target, visible, *, radius=4, travel=6, cycle=1.5
):
    """Integer patch search with bidirectional correlation and distinct-peak check."""
    import cv2 as cv

    if (
        source.shape != target.shape
        or source.ndim != 2
        or radius < 2
        or travel < 1
        or cycle <= 0
        or np.shape(visible) != (len(points),)
    ):
        raise ValueError("invalid patch inputs")
    uv, _ = project_camera(points, camera)
    x, y = np.rint(uv).astype(int).T
    h, w = source.shape

    def search(a, b):
        a = a.astype("f")
        b = b.astype("f")

        def avg(z):
            return cv.boxFilter(z, -1, (2 * radius + 1,) * 2)

        def stats(z):
            u = avg(z)
            return u, np.sqrt(np.maximum(avg(z * z) - u * u, 0))

        ma, sa = stats(a)
        mb, sb = stats(b)
        score = []
        steps = []
        for j in range(-travel, travel + 1):
            for i in range(-travel, travel + 1):

                def shift(z):
                    return np.roll(z, (-j, -i), axis=(0, 1))

                sd = shift(sb)
                r = (avg(a * shift(b)) - ma * shift(mb)) / (sa * sd + 1e-5)
                score.append(np.where((sa > 4) & (sd > 4), r, -1))
                steps.append((i, j))
        scores = np.stack(score)
        steps = np.array(steps)
        best = scores.argmax(0)
        flow = steps[best]
        peak = scores.max(0)
        for plane, (i, j) in zip(scores, steps):
            plane[(flow[:, :, 0] - i) ** 2 + (flow[:, :, 1] - j) ** 2 <= 4] = -1
        return flow, np.where((peak > 0.72) & (peak - scores.max(0) > 0.035), peak, 0)

    # Keep the search volume bounded for large frames.
    if h * w * (2 * travel + 1) ** 2 > 32000000:
        raise ValueError("crop the calibrated search region or reduce travel")
    f, c = search(source, target)
    b, k = search(target, source)
    margin = radius + travel
    idx = np.flatnonzero(
        np.asarray(visible, bool)
        & (x >= margin)
        & (x < w - margin)
        & (y >= margin)
        & (y < h - margin)
    )
    u, v = x[idx], y[idx]
    d = f[v, u]
    tx, ty = (np.column_stack((u, v)) + d).T
    ok = np.linalg.norm(d + b[ty, tx], axis=1) <= cycle
    weights = np.zeros(len(x))
    weights[idx] = np.minimum(c[v, u], k[ty, tx]) * ok
    delta = np.zeros_like(uv)
    delta[idx] = d
    return camera, delta, weights


def yaw_stereo(front, oblique, *, yaw, scale, offset, depth_range, cycle=1.5):
    """Rectified orthographic disparity for shared pitch, roll and elevation.

    yaw in radians, scale in pixels per unit. The oblique image projects
    u = cx + scale*(x*cos(yaw)-z*sin(yaw)) + offset, offset in pixels.
    Returns depth and a left/right consistency mask, not a filled surface.
    """
    import cv2 as cv
    a,b = map(np.asarray,(front,oblique))
    lo,hi = depth_range
    if (a.ndim != 2 or b.shape != a.shape or a.dtype != np.uint8 or b.dtype != np.uint8
            or not 0 < yaw < np.pi/2 or scale<=0 or hi<=lo or cycle<=0
            or not np.isfinite([yaw,scale,offset,lo,hi,cycle]).all()):
        raise ValueError("invalid calibrated stereo pair")
    c,s = np.cos(yaw),np.sin(yaw)
    y,x = np.indices(a.shape,dtype=np.float32)
    cx=(a.shape[1]-1)/2
    left=cv.remap(a,((x-cx)/c+cx).astype('f'),y,cv.INTER_LINEAR)
    right=cv.remap(b,(x+offset).astype('f'),y,cv.INTER_LINEAR)
    start=int(np.floor(lo*scale*s))
    count=int(np.ceil((hi*scale*s-start+1)/16))*16
    if count+abs(start)>=a.shape[1]:
        raise ValueError("disparity range too large")
    def solve(i,j,k):
        matcher=cv.StereoSGBM_create(k,count,5,200,800,1,31,8,60,2,cv.STEREO_SGBM_MODE_SGBM_3WAY)
        return matcher.compute(i,j).astype('f')/16
    d=solve(left,right,start)
    back=solve(right,left,1-start-count)
    rev=cv.remap(back,x-d,y,cv.INTER_NEAREST,borderValue=-1e5)
    valid=(d>=start)&(rev>=1-start-count)&(abs(d+rev)<=cycle)
    src=((x-cx)*c+cx).astype('f')
    depth=cv.remap(d,src,y,cv.INTER_NEAREST)/(scale*s)
    ok=cv.remap(valid.astype('uint8'),src,y,cv.INTER_NEAREST).astype(bool)
    return depth,ok&(depth>=lo)&(depth<=hi)


def consistent_flow(source, target, *, cycle=2., blur=2.):
    """Bidirectional DIS displacement and soft cycle confidence in source pixels."""
    import cv2 as cv
    if (source.shape != target.shape or source.ndim != 2 or source.dtype != np.uint8
            or target.dtype != np.uint8 or cycle <= 0 or blur <= 0):
        raise ValueError("expected matched grayscale images and positive scales")
    a,b = [cv.GaussianBlur(im,(0,0),blur) for im in (source,target)]
    def run(i,j):
        solver=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
        solver.setFinestScale(1)
        return solver.calc(i,j,None)
    flow=run(a,b)
    y,x=np.indices(a.shape,dtype='f')
    u,v=x+flow[...,0],y+flow[...,1]
    back=cv.remap(run(b,a),u,v,cv.INTER_LINEAR)
    valid=(u>=0)&(v>=0)&(u<a.shape[1]-1)&(v<a.shape[0]-1)
    return flow,valid/(1+np.sum((flow+back)**2,axis=2)/cycle**2)**2


def robust_field(samples, confidence, *, radii, tolerance, ridge=.05):
    """Coarse-to-fine normalized convolution of co-registered scalar residuals.
    Leading axis indexes observations. Missing measurements have zero confidence.
    """
    from scipy.ndimage import gaussian_filter
    a,w=map(lambda v:np.asarray(v,float),(samples,confidence))
    if (a.shape!=w.shape or a.ndim!=3 or not len(a) or not len(radii)
            or not np.isfinite([*radii,tolerance,ridge]).all()
            or min(*radii,tolerance,ridge)<=0 or not np.isfinite(w).all()
            or (w<0).any() or not np.isfinite(a[w>0]).all()):
        raise ValueError("invalid field or scales")
    a=np.where(w>0,a,0.)
    out=np.zeros(a.shape[1:])
    for level,sigma in enumerate(radii):
        residual=a-out
        scale=tolerance*(2 if level==0 else 1)
        weight=w/(1+(residual/scale)**2)
        num=gaussian_filter((weight*residual).sum(0),sigma)
        den=gaussian_filter(weight.sum(0),sigma)
        out+=num/(den+ridge)
    return out
