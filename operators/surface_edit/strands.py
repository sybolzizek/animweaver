"""Transport rooted strand bundles with surface edits."""

import numpy as np


def transport_strands(paths, displacement, *, length=1.0, tip_offset=0.0):
    """Apply a pointwise displacement field, length scales and eased tip offsets."""
    p = np.asarray(paths, float)
    if p.ndim != 3 or p.shape[2] != 3 or p.shape[1] < 2:
        raise ValueError("expected NxKx3 paths")
    scale = np.broadcast_to(np.asarray(length, float), (len(p),))
    if np.any(scale <= 0):
        raise ValueError("length scales must be positive")
    tip = np.broadcast_to(np.asarray(tip_offset, float), (len(p), 3))
    q = p + np.asarray(displacement(p.reshape(-1, 3))).reshape(p.shape)
    u = np.linspace(0, 1, p.shape[1])[None, :, None]
    result = (
        q[:, :1]
        + (q - q[:, :1]) * scale[:, None, None]
        + tip[:, None, :] * u * u * (3 - 2 * u)
    )
    if not np.isfinite(result).all():
        raise ValueError("invalid strand coordinates")
    return result


def guide_bundle(
    guide, width, count, *, seed=0, clusters=8, flyaway=0.08, tip_spread=0.0
):
    """Scatter coherent tapered sublocks around a sampled guide in its moving frame."""
    p = np.asarray(guide, float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 3 or not np.isfinite(p).all():
        raise ValueError("invalid guide")
    w = np.broadcast_to(np.asarray(width, float), (len(p),))
    if (
        count < 1
        or clusters < 1
        or not 0 <= tip_spread < 1
        or not 0 <= flyaway <= 1
        or not np.isfinite(w).all()
        or (w < 0).any()
    ):
        raise ValueError("invalid distribution")

    def unit(v):
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        if (n < 1e-10).any():
            raise ValueError("singular guide")
        return v / n

    t = unit(np.gradient(p, axis=0))
    a = np.zeros_like(t)
    a[0] = unit(np.cross(t[0], np.eye(3)[np.argmin(abs(t[0]))]))
    for i in range(1, len(t)):
        a[i] = unit(a[i - 1] - t[i] * np.dot(t[i], a[i - 1]))
    rng = np.random.default_rng(seed)
    group = rng.integers(clusters, size=count)
    u = np.linspace(0, 1, len(p))[None, :, None]
    centers = rng.normal(size=(clusters, 1, 2)) * 0.49
    waves = np.sin(u * 5 + rng.uniform(0, 6.28, (clusters, 1, 2))) * 0.32
    spread = np.where(rng.random((count, 1, 1)) < flyaway, 0.85, 0.15)
    offset = (centers + waves)[group] + spread * (
        rng.normal(size=(count, 1, 2)) + u * rng.normal(size=(count, 1, 2))
    )
    paths = p + w[None, :, None] * (
        a * offset[:, :, :1] + np.cross(t, a) * offset[:, :, 1:]
    )
    if tip_spread == 0:
        return paths
    # Shorten along each strand without translating roots or straightening bends.
    fraction = 1 - tip_spread * rng.random((count, 1))
    index = fraction * np.arange(len(p))
    lo = np.minimum(index.astype(int), len(p) - 2)
    row = np.arange(count)[:, None]
    return paths[row, lo] + (index - lo)[:, :, None] * (
        paths[row, lo + 1] - paths[row, lo]
    )


def drape_strands(xy, sample_depth, lift):
    """Lift NxK projected strand paths over a single visible depth surface."""
    uv = np.asarray(xy, float)
    if (
        uv.ndim != 3
        or uv.shape[-1] != 2
        or uv.shape[1] < 2
        or not np.isfinite(uv).all()
    ):
        raise ValueError("expected finite NxKx2 coordinates")
    depth = np.asarray(sample_depth(uv.reshape(-1, 2)), float)
    if depth.shape != (uv.shape[0] * uv.shape[1],):
        raise ValueError("expected one depth per sample")
    z = depth.reshape(uv.shape[:2]) + np.broadcast_to(lift, uv.shape[:2])
    if not np.isfinite(z).all():
        raise ValueError("missing surface or invalid lift")
    return np.concatenate([uv, z[..., None]], axis=-1)
