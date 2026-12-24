"""Bend weighted digit chains onto an elliptical handle in its moving frame."""

import numpy as np


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def conform(p, weights, radii, spacing, *, outer=False):
    p = np.asarray(p, float)
    w = np.asarray(weights, float)
    if w.shape != (5, 3, len(p)) or np.min(radii) <= 0 or spacing <= 0:
        raise ValueError("Invalid grip field")
    if np.min(w.sum(2)) <= 0:
        raise ValueError("Empty digit segment")
    centers = (w @ p) / w.sum(2)[:, :, None]
    vertical = unit(centers[1, 0] - centers[-1, 0])
    delta = np.zeros_like(p)
    rx, ry = radii
    for i, (chain, mask) in enumerate(zip(centers, w)):
        influence = mask.sum(0)
        sel = influence > 0.001
        along = unit(chain[-1] - chain[0])
        normal = unit(np.cross(along, vertical))
        basis = np.array([along, normal, np.cross(along, normal)])
        t, d, h = ((p[sel] - chain[0]) @ basis.T).T
        if i == 0:
            # Oppose the thumb across the palm.
            angle = -0.85 - t / rx
            height = spacing * (1.75 if outer else 2.0)
            if outer:
                angle = -1.65 - t / rx
        else:
            angle = (3.76 if outer else 2.55) + t / np.mean(radii)
            height = spacing * ((2.13 if outer else 2.77) - i)
        sign = -1 if i == 0 else 1
        # Local third axis points down. Preserve the cross-section orientation.
        target = np.stack(
            (
                (rx + sign * d) * np.cos(angle),
                (ry + sign * d) * np.sin(angle),
                height - h,
            ),
            axis=1,
        )
        delta[sel] += (target - p[sel]) * influence[sel, None]
    return p + delta / np.maximum(1, w.sum((0, 1)))[:, None]


def diffuse(p, goal, weights, edges, iterations=24):
    """Spread displacement from the metacarpals and fade before the wrist."""
    i, j = np.asarray(edges).T
    a, b = np.r_[i, j], np.r_[j, i]
    degree = np.maximum(1, np.bincount(a, minlength=len(p)))[:, None]
    seed = goal - p
    hold = np.clip(weights.sum((0, 1)), 0, 1)[:, None]
    d = seed.copy()
    for _ in range(iterations):
        avg = (
            np.stack([np.bincount(a, weights=x[b], minlength=len(p)) for x in d.T], 1)
            / degree
        )
        d = seed + (1 - hold) * avg * 0.98
    return p + d


def limit_stretch(rest, target, edges, *, limit=1.15, steps=80):
    """Jacobi edge projection with free vertices and a dead band."""
    if limit < 1 or steps < 1:
        raise ValueError("invalid strain settings")
    a, b = np.asarray(edges).T
    p = np.array(target, float, copy=True)
    d = np.linalg.norm(rest[a] - rest[b], axis=1)
    for _ in range(steps):
        v = p[b] - p[a]
        length = np.linalg.norm(v, axis=1)
        diff = length - np.clip(length, d / limit, d * limit)
        hit = np.abs(diff) > 1e-6
        if not hit.any():
            break
        shift = v[hit] * (0.47 * diff[hit] / np.maximum(length[hit], 1e-10))[:, None]
        idx = np.r_[a[hit], b[hit]]
        avg = np.stack(
            [np.bincount(idx, weights=np.r_[x, -x], minlength=len(p)) for x in shift.T],
            1,
        )
        p += avg / np.maximum(1, np.bincount(idx, minlength=len(p)))[:, None]
    return p
