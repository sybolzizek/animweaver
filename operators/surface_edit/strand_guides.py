"""Screen-space groom editing. Transfer the curl relative to each guide chord."""

import numpy as np


def guide_chords(paths, roots, tips, *, bow=0.0, curl=1.0):
    p, a, b = map(lambda x: np.asarray(x, float), (paths, roots, tips))
    if (
        p.ndim != 3
        or p.shape[-1] != 2
        or p.shape[1] < 2
        or not len(p)
        or a.shape != (len(p), 2)
        or b.shape != a.shape
        or not np.isfinite(p).all()
        or not np.isfinite([a, b]).all()
    ):
        raise ValueError("expected finite 2D strands and endpoint pairs")

    def axes(v):
        length = np.linalg.norm(v, axis=1, keepdims=True)
        if np.any(length < 1e-9):
            raise ValueError("zero length strand chord")
        t = v / length
        return np.stack([t, t[:, ::-1] * [-1, 1]], axis=1)

    u = p[:, -1] - p[:, 0]
    v = b - a
    t = np.linspace(0, 1, p.shape[1])[None, :, None]
    delta = p - p[:, :1] - t * u[:, None]
    local = delta @ axes(u).transpose(0, 2, 1)
    local *= np.broadcast_to(curl, (len(p),))[:, None, None]
    local[:, :, 1] += (
        np.broadcast_to(bow, (len(p),))[:, None] * (4 * t * (1 - t))[0, :, 0]
    )
    result = a[:, None] + v[:, None] * t + local @ axes(v)
    if not np.isfinite(result).all():
        raise ValueError("invalid strand parameters")
    return result
