"""Rest-space patch frames, material section constraints and coupled shell contact."""

import numpy as np
from scipy.spatial import cKDTree
from .differential import section_rows


def patch_frame(vertices, faces, center, radii, outward, tangent):
    """Area-weighted local frame and compact support on an ellipsoidal surface patch."""
    if np.any(np.asarray(radii) <= 0):
        raise ValueError("invalid patch radii")
    w = np.maximum(0, 1 - np.sum(((vertices - center) / radii) ** 2, axis=1)) ** 2
    a, b, c = faces[w[faces].mean(1) > 0].T
    normals = np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a])
    normal = (normals * w[a, None] * np.sign(normals @ outward)[:, None]).sum(0)

    def unit(v):
        length = np.linalg.norm(v)
        if length < 1e-10:
            raise ValueError("empty patch or degenerate axes")
        return v / length

    n = unit(normal)
    t = unit(tangent - n * np.dot(n, tangent))
    return w, np.column_stack((t, np.cross(n, t), n))


def section_penalty(vertices, edges, modes, origin, frame, offsets, axis=0, radius=15):
    """Limit local changes in shape relative to each section's mean motion."""
    h = np.zeros((modes.shape[-1],) * 2)
    counts = []
    for offset in offsets:
        n = frame[:, axis]
        rows = section_rows(vertices, edges, origin + offset * n, n)
        rows = rows[np.linalg.norm(rows @ vertices - origin, axis=1) < radius]
        counts.append(rows.shape[0])
        if rows.shape[0] < 2:
            continue
        d = (rows @ modes.reshape(len(vertices), -1)).reshape(rows.shape[0], 3, -1)
        a = (d - d.mean(0)).reshape(-1, modes.shape[-1])
        h += a.T @ a / rows.shape[0]
    return h / max(1, len(offsets)), counts


def shell_rows(
    points, modes, shell, center, translation, coeff, clearance=0.05, *, neighbors=1
):
    """Re-query shell samples and linearize signed gap against both moving surfaces."""
    dp = modes - translation
    q = points + dp @ coeff
    if neighbors > 1:
        # Continuous radial gap between samples. A hard nearest-point switch
        # corrupts finite differences when the shell rotates under a lid.
        if neighbors >= len(shell) or dp.shape[-1]:
            raise ValueError("smooth gap is for value queries with a sampled shell")
        radial = shell - center
        radius = np.linalg.norm(radial, axis=1)
        v = q - center
        length = np.linalg.norm(v, axis=1)
        if (radius < 1e-12).any() or (length < 1e-12).any():
            raise ValueError("undefined shell direction")
        dist, idx = cKDTree(radial / radius[:, None]).query(
            v / length[:, None], k=neighbors + 1
        )
        w = (
            np.maximum(0.0, 1 - (dist[:, :-1] / np.maximum(dist[:, [-1]], 1e-12)) ** 2)
            ** 2
        )
        w[w.sum(1) < 1e-14] = 1.0
        r = (w * radius[idx[:, :-1]]).sum(1) / w.sum(1)
        return np.empty((len(q), 0)), length - r - clearance
    _, idx = cKDTree(shell).query(q)
    near = shell[idx]
    n = near - center
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-10)
    return np.einsum("ij,ijk->ik", n, dp), np.sum((q - near) * n, axis=1) - clearance
