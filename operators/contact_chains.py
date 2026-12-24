"""Fit a common rigid base plus articulated chains against sparse prop-space observations."""

import numpy as np


def fit_contacts(
    chains, base, translation, targets, weights, axes, stiffness, scale=0.005
):
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    chains = np.asarray(chains, float)
    n, k, _ = chains.shape
    axes = np.asarray(axes, float)
    if axes.shape != (n, k - 1, 3, 3) or not np.isfinite(chains).all() or scale <= 0:
        raise ValueError("Expected one 3x3 basis per joint")

    def forward(x):
        R = Rotation.from_rotvec(x[:3]).as_matrix() @ base
        p = translation + x[3:6] * scale
        local = (
            Rotation.from_rotvec(
                np.einsum("nkij,nkj->nki", axes, x[6:].reshape(n, k - 1, 3)).reshape(
                    -1, 3
                )
            )
            .as_matrix()
            .reshape(axes.shape)
        )
        v = chains[:, 0] @ R.T + p
        coords = [v]
        parent = R
        for j in range(k - 1):
            parent = parent @ local[:, j]
            v = v + np.einsum("nij,nj->ni", parent, chains[:, j + 1] - chains[:, j])
            coords.append(v)
        return np.stack(coords, 1), p, R, local

    def residual(x):
        out = forward(x)[0]
        return np.r_[
            ((out - targets) * np.asarray(weights)[..., None] / scale).ravel(),
            x[:3] * 2,
            x[3:6] * 0.18,
            x[6:] * np.ravel(stiffness),
        ]

    sol = least_squares(residual, np.zeros(6 + 3 * (k - 1) * n), max_nfev=48)
    return forward(sol.x)
