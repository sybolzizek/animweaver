"""Per-observation confidence. Auxiliary estimates never replace primary targets."""
import numpy as np


def confidence(primary, auxiliary, *, tolerance, visibility=1., shadow=0., photometric=False):
    """Soft disagreement penalty in aligned coordinates. Missing auxiliary is neutral."""
    a,b = np.asarray(primary,float),np.asarray(auxiliary,float)
    if a.shape != b.shape or a.ndim < 2 or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("expected matching observations and a positive tolerance")
    v,s = (np.broadcast_to(np.asarray(t,float),a.shape[:-1]) for t in (visibility,shadow))
    if not np.all((v>=0)&(v<=1)&(s>=0)&(s<=1)):
        raise ValueError("expected probabilities")
    valid = np.isfinite(a).all(-1)
    delta = np.where((valid & np.isfinite(b).all(-1))[...,None],a-b,0.)
    return valid*v*(1-s if photometric else 1)/np.hypot(1,np.linalg.norm(delta,axis=-1)/tolerance)


def ensemble_confidence(primary, variants, **options):
    """Median across aligned variants. Correlated edits do not multiply evidence."""
    a = np.asarray(variants, float)
    if not len(a) or a.shape[1:] != np.shape(primary):
        raise ValueError("expected a stack of aligned variants")
    scores = np.stack([confidence(primary, row, **options) for row in a])
    valid = np.isfinite(a).all(-1)
    fallback = confidence(primary, primary, **options)
    scores = np.where(valid, scores, np.nan)
    scores[0] = np.where(valid.any(0), scores[0], fallback)
    return np.nanmedian(scores,axis=0)
