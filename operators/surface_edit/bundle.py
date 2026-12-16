"""Regularized bundle adjustment for shared linear shape and independent cameras."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .projection import _active_pixels, _edge_fraction, project_camera


def camera_matrix(seed, center, params):
    """Seed is a scaled orthographic camera. Last parameter is inverse distance."""
    seed = np.asarray(seed, float)
    if (seed.shape != (3,4) or not np.isfinite(seed).all()
            or seed[2,3] <= 0 or np.any(seed[2,:3] != 0)):
        raise ValueError("expected orthographic seed, supply perspective via inverse distance")
    seed = seed / seed[2,3]
    s = np.linalg.norm(seed[0,:3])
    if not s:
        raise ValueError("zero camera scale")
    axes = seed[:2,:3] / s
    if not np.allclose(axes @ axes.T, np.eye(2), atol=1e-5):
        raise ValueError("expected orthogonal equal-scale seed axes")
    rot = Rotation.from_rotvec(params[:3]).as_matrix() @ np.vstack(
        (axes, np.cross(*axes)))
    m = np.eye(3,4)
    m[:2,:3] = rot[:2] * s * np.exp(params[3])
    m[:2,3] = seed[:2,3] + params[4:6]
    m[2,:3] = rot[2] * params[6]
    m[2,3] = 1.
    m[:2,:3] += np.outer(center, m[2,:3])
    return m


def bundle_fit(points, seeds, centers, targets, weights, layers=(), *,
               distance, pixel_sigma=2., prior=1., perspective=True, contours=(), rounds=4):
    """Fit views first, then progressively release Nx3xK shape bases.
    Distance is a scale for inverse-depth regularization in model units.
    Zero-weight coordinates may be missing. Keep principal points fixed.
    Each contour supplies (view index, rest vertices, triangle indices,
    vertex modes in concatenated layer order, target pixels, confidence,
    eligible vertex indices or None). Appends one state per rematch round.
    """
    matches = []
    if contours and rounds < 1:
        raise ValueError("positive contour round count required")
    p, seeds, centers, y = map(lambda a: np.asarray(a, float),
                                (points, seeds, centers, targets))
    n = len(seeds)
    w = np.broadcast_to(np.asarray(weights, float), y.shape)
    if (p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all()
            or y.shape != (n,len(p),2) or centers.shape != (n,2)
            or not np.isfinite(centers).all() or not np.isfinite([distance,pixel_sigma,prior]).all()
            or seeds.shape != (n,3,4) or not n or np.any(w < 0)
            or not np.isfinite(w).all() or min(distance,pixel_sigma,prior)<=0
            or not np.isfinite(y[w>0]).all() or np.any(~w.any(axis=(1,2)))):
        raise ValueError("invalid camera observations")
    scales = np.array([.08,.08,.08,.07,10.,10.,1./distance])
    ceiling = min(4., .85*distance/max(1.,np.linalg.norm(p,axis=1).max()))
    size = 7 if perspective else 6
    def matrices(x):
        params = np.zeros((n,7))
        params[:,:size] = x[:size*n].reshape(n,size)
        return np.stack([camera_matrix(a,c,t*scales)
                         for a,c,t in zip(seeds,centers,params)])
    def residual(x):
        q = p + basis @ x[n*size:]
        cams = matrices(x)
        err = np.stack([project_camera(q,m)[0] for m in cams]) - y
        extra = []
        for view,rest,modes,normal,target,conf in matches:
            uv = project_camera(rest + modes @ x[n*size:],cams[view])[0]
            extra.extend(conf*((uv-target)*normal).sum(1)/pixel_sigma)
        return np.r_[np.sqrt(w[w>0])*err[w>0]/pixel_sigma,
                     x[:n*size], x[n*size:]/prior, extra]
    x = np.zeros(n*size)
    basis = np.empty((*p.shape,0))
    if perspective:
        x[6::7] = ceiling / 4
    history = []
    for layer in [basis,*layers]:
        basis = np.concatenate((basis,layer),axis=2)
        x = np.r_[x,np.zeros(layer.shape[-1])]
        lo,hi = np.full_like(x,-3.),np.full_like(x,3.)
        if perspective:
            lo[6:n*size:7], hi[6:n*size:7] = 0.,ceiling
        fit = least_squares(residual,x,bounds=(lo,hi),loss='soft_l1',max_nfev=100)
        if not fit.success:
            raise RuntimeError(fit.message)
        x = fit.x
        history.append((matrices(x),x[n*size:].copy()))
    if contours:
        for _ in range(rounds):
            cams = matrices(x)
            matches = [hit for spec in contours
                       if (hit := _match_contour(spec,cams,x[n*size:])) is not None]
            if not matches:
                break
            x[np.abs(x) < 1e-12] = 0.
            fit = least_squares(residual,x,bounds=(lo,hi),loss="soft_l1",max_nfev=80)
            if not fit.success:
                raise RuntimeError(fit.message)
            x = fit.x
            history.append((matrices(x),x[n*size:].copy()))
    return history


def _match_contour(spec, cameras, coef):
    """Freeze material coordinates only for the current inner solve."""
    from .sliding import sliding_edges
    view, rest, faces, modes, target, weight, candidates = spec
    target, weight, _ = _active_pixels(target, weight)
    if not len(target):
        return None
    m = cameras[view]
    q = rest + modes @ coef
    err, edges, _, _ = sliding_edges(q,faces,m,target,candidates=candidates,
                                     boundary=False)
    uv = project_camera(q,m)[0]
    a,b = edges.T
    e = uv[b]-uv[a]
    length = np.linalg.norm(e,axis=1)
    normal = e[:,::-1]*[-1,1]/length[:,None]
    t = np.clip(((target+err-uv[a])*e).sum(1)/length**2,0,1)
    depth = q @ m[2,:3]+m[2,3]
    t = _edge_fraction(t, depth[a], depth[b])
    def mix(values):
        return values[a]+(values[b]-values[a])*t.reshape((-1,)+(1,)*(values.ndim-1))
    return view,mix(rest),mix(modes),normal,target,np.sqrt(weight)


