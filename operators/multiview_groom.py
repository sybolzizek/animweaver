"""Calibrated strand bundle fitting, units in mm. Directional observations are unoriented."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree
from .reference_fields import guide_field, flow


class HairView:
    def __init__(self, rgb, mask, camera):
        self.M = np.asarray(camera, float)
        self.flow = flow(rgb, mask)
        dist, ix = distance_transform_edt(~np.asarray(mask, bool), return_indices=True)
        self.pull = (ix - np.indices(mask.shape))[::-1].astype("f")
        self.pull *= np.minimum(1, 24 / np.maximum(1, dist))

    def fit(self, g):
        uv = g @ self.M[:, :3].T + self.M[:, 3]
        coordinates = uv[..., ::-1].transpose(2, 0, 1)
        shift = np.stack(
            [
                map_coordinates(a, coordinates, order=1, mode="constant")
                for a in self.pull
            ],
            2,
        )
        tangents = guide_field(g, self.M, self.flow, 0.82)
        return tangents - g + shift @ np.linalg.pinv(self.M[:, :3]).T


def bundles(paths, views, weights, surface, *, count, gap, root_range=4, gather=0.48):
    """Group by full path. Solve the low-frequency guides, reattach strand residuals.
    The surface is a KD tree of dense samples. Limit tip gaps separately from root contact.
    """
    from scipy.cluster.vq import kmeans2

    paths = np.asarray(paths, float)
    if len(weights) != len(views) or not 1 <= count <= len(paths) or gap <= 0:
        raise ValueError("invalid fit settings")
    n, t, _ = paths.shape
    _, labels = kmeans2(
        paths[:, ::4].reshape(n, -1), count, minit="++", iter=12, seed=42
    )
    _, labels = np.unique(labels, return_inverse=True)
    labels = labels.ravel()
    centers = np.zeros((labels.max() + 1, t, 3))
    np.add.at(centers, labels, paths)
    centers /= np.bincount(labels)[:, None, None]
    s = np.linspace(0, 1, t)[None, :, None]
    g = centers.copy()
    for _ in range(3):
        delta = sum(weight * view.fit(g) for weight, view in zip(weights, views))
        g += gaussian_filter1d(delta, 1.7, axis=1) * np.minimum(1, s * 3) * 0.47
    # Concentrate the fibers along the measured flow; preserve independent ends.
    q = g[labels] + (paths - centers[labels]) * (
        1 - gather * np.sin(np.pi * s * 0.88) ** 2
    )
    # Tangential separation near the root follows the source part, without floating roots.
    dist, idx = surface.query(q[:, 0])
    root = surface.data[idx] - q[:, 0]
    q += root[:, None, :] * np.exp(-((s * (t - 1) / root_range) ** 2))
    # A loose upper bound only toward tips. Avoid shrink-wrapping the entire midshaft.
    dist, idx = surface.query(q[:, -10:])
    excess = np.maximum(0, dist - gap)
    disp = (surface.data[idx] - q[:, -10:]) * (
        (excess / np.maximum(dist, 0.001)) * np.linspace(0, 1, 10)
    )[..., None]
    q[:, -10:] += gaussian_filter1d(disp, 1.35, axis=1)
    return q, labels


def surface_samples(v, f, rounds=2):
    for _ in range(rounds):
        i, j, k = f.T
        a, b, c = np.arange(3 * len(f)).reshape(3, -1) + len(v)
        v = np.vstack(
            [v, (v[i] + v[j]) * 0.5, (v[j] + v[k]) * 0.5, (v[k] + v[i]) * 0.5]
        )
        f = np.vstack([np.c_[i, a, c], np.c_[a, j, b], np.c_[c, b, k], np.c_[a, b, c]])
    return cKDTree(np.unique(v, axis=0))
