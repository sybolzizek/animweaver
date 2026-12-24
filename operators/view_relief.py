"""Fuse relative depth and camera normals for a single visible image surface."""
import numpy as np

def visible_depth(depth, normal, mask, confidence, *, scale, radius=7, slope_limit=1.5):
    """Pixel depths, image axes right/down, outward -Z. Only mask interior is observed."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    from scipy.fft import dctn, idctn
    z,n,m,c=map(np.asarray,(depth,normal,mask,confidence))
    if z.ndim!=2 or n.shape!=z.shape+(3,) or c.shape!=z.shape or m.shape!=z.shape or not m.any() or not np.isfinite([scale,radius,slope_limit]).all() or min(scale,radius,slope_limit)<=0:
        raise ValueError("Invalid view")
    m=m.astype(bool)
    if not all(np.isfinite(v[m]).all() for v in (z,n,c)):
        raise ValueError("Nonfinite surface")
    iy,ix=distance_transform_edt(~m,return_distances=False,return_indices=True)
    base=gaussian_filter(z[iy,ix].astype(float)*scale,1.5)
    slope=np.clip(n[iy,ix,:2]/np.maximum(.24,-n[iy,ix,2:]),-slope_limit,slope_limit)
    weight=np.clip(c[iy,ix],0,1)*np.clip(distance_transform_edt(m)/6,0,1)
    # Solve for a correction to the depth prior with Neumann boundaries.
    rhs=np.zeros_like(base)
    denom=radius**-2
    for axis in (0,1):
        a,b=(slice(None,-1),slice(1,None)) if axis==0 else ((slice(None),slice(None,-1)),(slice(None),slice(1,None)))
        g=(slope[a][...,1-axis]+slope[b][...,1-axis])*.5
        d=(g-(base[b]-base[a]))*np.minimum(weight[a],weight[b])
        rhs[a]-=d
        rhs[b]+=d
        k=2-2*np.cos(np.pi*np.arange(base.shape[axis])/base.shape[axis])
        denom=denom+(k[:,None] if axis==0 else k[None,:])
    return base+idctn(dctn(rhs,norm='ortho')/denom,norm='ortho')
