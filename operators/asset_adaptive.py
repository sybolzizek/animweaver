"""Observation-driven remeshing, with no fixed asset topology."""

import numpy as np
from scipy.spatial import cKDTree
from .surface_edit.reconstruction import _prepare, _rays, _frame
from .surface_edit.graph_fit import local_guard
from .surface_edit.projection import project_camera
from .asset_feedback import pixel_gate


def decompose(raw, image):
    """Robust low-order diffuse lighting estimate in linear space."""
    v = _prepare(raw)
    a = np.asarray(image)
    x = a.astype(float) / (255 if a.dtype == np.uint8 else 1)
    if x.ndim == 2:
        x = np.repeat(x[..., None], 3, 2)
    if (
        x.shape != (*v.depth.shape, 3)
        or not np.isfinite(x).all()
        or x.min() < 0
        or x.max() > 1
    ):
        raise ValueError("expected aligned RGB or gray")
    return lighting(x, v.normals, v.confidence)


def lighting(x, normals, confidence):
    """Estimate low-order illumination from unit normals and normalized RGB."""
    y, u = np.where(confidence > 0)
    if not len(y):
        raise ValueError("empty lighting support")
    n = normals[y, u]
    X = np.column_stack((np.ones(len(n)), n))
    linear = x[y, u] ** 2.2
    value = np.log(0.005 + linear @ np.array([0.213, 0.715, 0.072]))
    w = confidence[y, u]
    for _ in range(4):
        coef = np.linalg.solve(
            (X.T * w) @ X + np.diag([0, *([len(n) * 0.03] * 3)]), X.T @ (w * value)
        )
        w = confidence[y, u] / (1 + ((value - X @ coef) / 0.45) ** 2)
    light = np.ones(confidence.shape)
    light[y, u] = np.exp(np.clip(n @ coef[1:], -1, 1))
    diffuse = np.clip(x / light[..., None] ** (1 / 2.2), 0, 1)
    return diffuse, light


def split(p, f, e, marked):
    """Split shared edges once, retaining orientation and original indices."""
    mid = {tuple(pair): len(p) + i for i, pair in enumerate(e[marked])}
    out = []
    for tri in f.tolist():
        ids = [mid.get(tuple(sorted((tri[i], tri[(i + 1) % 3])))) for i in range(3)]
        count = sum(i is not None for i in ids)
        if count == 0:
            out.append(tri)
            continue
        k = next(
            i
            for i in range(3)
            if ids[i] is not None and (count != 2 or ids[(i + 1) % 3] is not None)
        )
        a, b, c = tri[k:] + tri[:k]
        m, n, r = ids[k:] + ids[:k]
        if count == 1:
            out.extend([(a, m, c), (m, b, c)])
        elif count == 2:
            out.extend([(a, m, c), (m, n, c), (m, b, n)])
        else:
            out.extend([(a, m, r), (m, b, n), (r, n, c), (m, n, r)])
    return np.vstack((p, p[e[marked]].mean(1))), np.asarray(out)


def _cloud(raw):
    v = _prepare(raw)
    y, x = np.where(v.confidence > 0.05)
    if len(x) < 4:
        raise ValueError("insufficient confident depth samples")
    origin, ray = _rays(v.camera, np.c_[x, y])
    return v, cKDTree(origin + ray * v.depth[y, x, None]), v.confidence[y, x]


def _offset(p, clouds, limit):
    shifts = []
    weights = []
    for v, tree, w in clouds:
        uv, _ = project_camera(p, v.camera)
        x, y = np.rint(uv).astype(int).T
        h, width = v.depth.shape
        ok = (x >= 0) & (x < width) & (y >= 0) & (y < h)
        x = x.clip(0, width - 1)
        y = y.clip(0, h - 1)
        d, idx = tree.query(p, k=4)
        z = p @ _frame(v.camera)[2]
        ok &= (v.confidence[y, x] == 0) | (abs(z - v.depth[y, x]) < limit * 1.5)
        weight = ok[:, None] * w[idx] * np.maximum(0, 1 - (d / limit) ** 2) ** 2
        shifts.append(((tree.data[idx] - p[:, None]) * weight[..., None]).sum(1))
        weights.append(weight.sum(1))
    support = np.sum(weights, 0)
    return np.sum(shifts, 0) / np.maximum(support[:, None], 1e-9), support


def grow(
    vertices,
    faces,
    views,
    images,
    *,
    limit,
    radius,
    validation=None,
    rounds=2,
    budget=50000,
    pins=(),
):
    """Free XYZ updates and residual-driven conforming subdivision on registered depth."""
    if (
        not 0 < limit <= radius
        or rounds < 1
        or budget < 0
        or len(views) < 2
        or set(views) != set(images)
    ):
        raise ValueError("need matched views and positive metric bounds")
    p = np.asarray(vertices, float).copy()
    f = np.asarray(faces, int)
    clouds = [_cloud(v) for v in views.values()]
    layers = {k: decompose(v, images[k]) for k, v in views.items()}
    from .asset_feedback import refine

    q, log = refine(
        p,
        f,
        p,
        views,
        {k: a for k, (a, _) in layers.items()},
        regions={"all": np.ones(len(p))},
        pins=pins,
        limit=limit,
    )
    rest = p.copy()
    p = q
    history = []
    for i in range(rounds):
        e = np.unique(
            np.sort(np.stack((f, np.roll(f, 1, axis=1)), 2).reshape(-1, 2), 1), axis=0
        )
        shift, w = _offset(p, clouds, limit)
        mid = p[e].mean(1)
        delta, s = _offset(mid, clouds, limit)
        score = np.linalg.norm(delta - shift[e].mean(1), axis=1) * np.minimum(s / 3, 1)
        length = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)
        ids = np.flatnonzero((length > limit * 0.35) & (score > limit * 0.055))
        ids = ids[np.argsort(-score[ids])[:budget]]
        budget -= len(ids)
        rest, _ = split(rest, f, e, ids)
        p, f = split(p, f, e, ids)
        p, _ = local_guard(rest, f, rest, p)
        move, support = _offset(p, clouds, limit)
        trial = p + move * np.minimum(support[:, None] / 3, 1) * 0.85
        trial[list(pins)] = rest[list(pins)]
        dr = trial - rest
        trial = rest + dr / np.maximum(
            1, np.linalg.norm(dr, axis=1, keepdims=True) / limit
        )
        p, _ = local_guard(rest, f, p, trial)
        history.append(dict(added=len(ids), faces=len(f)))
    result = dict(positions=p, faces=f, history=history, layers=layers, feedback=log)
    if validation is not None:
        decision = pixel_gate(
            np.asarray(vertices),
            p,
            np.asarray(faces),
            validation,
            radius,
            candidate_faces=f,
        )
        result["validation"] = decision
        if decision["winner"] == "base":
            result.update(
                candidate=p,
                candidate_faces=f,
                positions=np.array(vertices),
                faces=np.array(faces),
            )
    return result
