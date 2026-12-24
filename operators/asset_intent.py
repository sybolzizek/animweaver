"""Compile named image observations into shared surface constraints."""

import numpy as np
from scipy import sparse
from . import asset_rgb as rgb
from .reference_volume import normals
from .reference_shape import zbuffer, visibility
from .surface_edit.graph_fit import local_guard


def adjacency(p, f):
    edges = np.unique(
        np.sort(np.c_[f.ravel(), np.roll(f, 1, axis=1).ravel()], axis=1), axis=0
    )
    a, b = edges.T
    g = sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(len(p), len(p))).tocsr()
    g = g + g.T
    return edges, sparse.diags(1 / np.maximum(1, g.sum(1).A1)) @ g


def observe(p, f, views, images, rules):
    """Soft normalized image boxes and optional image masks, fused only on visible faces."""
    if not rules or "regions" in rules[0]:
        raise ValueError("first rule is fallback")
    n = normals(p, f)
    scores = np.zeros((len(p), len(rules)))
    scores[:, 0] = 0.18
    cache = {}
    for k, rule in enumerate(rules[1:], 1):
        for item in rule["regions"]:
            index = item["view"]
            if index not in cache:
                v = views[index]
                h, w = v.mask.shape
                facing = visibility(p, n, v, zbuffer(p, f, v), tolerance=5 / v.scale[0])
                intensity = v.sample(images[index].astype("f").mean(2) / 255, p)
                cache[index] = v.pixels(p) / [w, h], np.sqrt(facing), intensity
            xy, weight, intensity = cache[index]
            if "mask" in item:
                strength = views[index].sample(np.asarray(item["mask"], float), p)
            else:
                a, b = np.array(item["box"], float).reshape(2, 2)
                if (a >= b).any() or a.min() < 0 or b.max() > 1:
                    raise ValueError("invalid box")
                r = abs((2 * xy - a - b) / (b - a))
                strength = np.clip((1 - (r**4).sum(1)) * 2, 0, 1)
            if "dark" in item:
                strength *= np.clip((item["dark"] - intensity) * 4 + 0.5, 0.2, 1)
            scores[:, k] = np.maximum(scores[:, k], strength * weight)
    edges, g = adjacency(p, f)
    for _ in range(4):
        scores = 0.38 * scores + 0.62 * (g @ scores)
    labels = scores[f].mean(1).argmax(1)
    return labels, edges, g


def quadratic(p, ids, n):
    """Fit a robust local height polynomial around the observed patch normal."""
    center = p[ids].mean(0)
    z = n[ids].mean(0)
    if len(ids) < 12 or np.linalg.norm(z) < 0.28:
        raise ValueError("patch needs one dominant facing")
    z /= np.linalg.norm(z)
    x = np.cross(z, np.eye(3)[abs(z).argmin()])
    x /= np.linalg.norm(x)
    u, v, h = ((p[ids] - center) @ np.stack((x, np.cross(z, x), z)).T).T
    A = np.column_stack((u * u, v * v, u * v, u, v, np.ones_like(h)))
    weights = np.ones_like(h)
    for _ in range(5):
        target = A @ np.linalg.lstsq(A * weights[:, None], h * weights, rcond=None)[0]
        err = target - h
        weights = 1 / np.sqrt(1 + (err / max(1e-7, 2 * np.median(abs(err)))) ** 2)
    return err[:, None] * z


def solve(p, f, views, images, rules, *, ring, limit, joints=()):
    names = [r["name"] for r in rules]
    if len(set(names)) != len(rules) or not np.isfinite(limit) or limit <= 0:
        raise ValueError("invalid component spec")
    labels, _, g = observe(p, f, views, images, rules)
    D, W = rgb.stereo_offsets(p, f, views, images, ring, limit=limit)
    n = normals(p, f)
    votes = np.zeros((len(p), len(rules)))
    np.add.at(votes, (f.ravel(), labels.repeat(3)), 1)
    total = votes.sum(1, keepdims=True)
    votes /= np.maximum(1, total)
    target = p.copy()
    bend = np.zeros(len(p))
    for k, r in enumerate(rules):
        part = votes[:, k]
        ids = np.flatnonzero(part > 0.5)
        if len(ids) == 0:
            raise ValueError("no observed surface: " + names[k])
        gain = r.get("stereo", 1.0)
        if not 0 <= gain <= 1 or r.get("bend", 1) < 0:
            raise ValueError("invalid weights")
        target += n * (D * W * gain * part)[:, None]
        bend += part * r.get("bend", 1.0)
        if r.get("smooth_shell"):
            target[ids] += quadratic(p, ids, n) * part[ids, None] * r["smooth_shell"]
    seam = np.zeros(len(p))
    for a, b, depth in joints:
        if not 0 <= depth < limit:
            raise ValueError("invalid groove")
        border = (votes[:, names.index(a)] > 0) & (votes[:, names.index(b)] > 0)
        seam[border] = np.maximum(seam[border], depth)
    L = sparse.eye(len(p)) - g
    A = sparse.eye(len(p)) + L.T @ sparse.diags(bend) @ L
    q = sparse.linalg.spsolve(A.tocsc(), target)
    q -= normals(q, f) * (0.65 * seam + 0.35 * (g @ seam))[:, None]
    change = q - p
    q = p + change / np.maximum(
        1, np.linalg.norm(change, axis=1, keepdims=True) / limit
    )
    q, alpha = local_guard(p, f, p, q, repair_steps=4)
    return (
        q,
        labels,
        dict(
            faces=dict(zip(names, np.bincount(labels, minlength=len(names)).tolist())),
            seam_vertices=int((seam > 0).sum()),
            retained=float(alpha.mean()),
            motion=float(np.linalg.norm(q - p, axis=1).mean()),
        ),
    )
