"""Remove bulk translation from morph differences before a regional rig-space blend."""

import numpy as np


def local_difference(source, target, anchors, weights):
    delta = np.asarray(target, float) - np.asarray(source, float)
    if delta.ndim != 2 or delta.shape[1] != 3 or not np.isfinite(delta).all():
        raise ValueError("Expected finite matching XYZ rows")
    anchor_delta = delta[anchors]
    if not len(anchor_delta):
        raise ValueError("Need stable anchors")
    shift = np.median(anchor_delta, axis=0)
    return (delta - shift) * np.asarray(weights).reshape(len(delta), 1), shift
